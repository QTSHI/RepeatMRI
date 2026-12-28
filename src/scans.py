geometries = [
    json.loads(line[5:])
    for line in (root / "geometry.log").read_text().splitlines()
    if line.startswith("Maps ")
]
assert len(geometries) == 50
"""Use the same refitted maps and kernels for both model groups. No clean truth is assumed on acquired scans."""


def evaluate_scans():
    import cupy as cp
    from scipy.ndimage import spline_filter, map_coordinates
    from scipy.spatial.transform import Rotation

    # A pull transform in x,y,z indices samples C-contiguous arrays in z,y,x.
    kernel = cp.RawKernel(
        r"""
    __device__ void taps(double v, int n, int *ix, float *L, float *B, float *S) {
        int base=(int)floor(v);
        float f=(float)(v-base), u=1.f-f;
        L[0]=u; L[1]=f;
        B[0]=u*u*u/6.f;
        B[1]=(4.f-6.f*f*f+3.f*f*f*f)/6.f;
        B[2]=(4.f-6.f*u*u+3.f*u*u*u)/6.f;
        B[3]=f*f*f/6.f;
        float sum=0.f;
        #pragma unroll
        for(int k=0;k<6;++k){
            int j=base-2+k;
            ix[k]=j<0 ? -j : (j>=n ? 2*n-2-j : j);
            float d=f+float(2-k);
            S[k]=fabsf(d)<1e-5f ? 1.f : 0.3039635509270133f*sinpif(d)*sinpif(d/3.f)/(d*d);
            sum+=S[k];
        }
        #pragma unroll
        for(int k=0;k<6;++k) S[k]/=sum;
    }
    template<int K> __device__ float sample3(const float *a, int *ix, int *iy, int *iz,
                                               float *x, float *y, float *z) {
        constexpr int shift=(6-K)/2;
        float v=0.f;
        #pragma unroll
        for(int k=0;k<K;++k){
            float row=0.f;
            #pragma unroll
            for(int j=0;j<K;++j){
                const float *r=a+(iz[k+shift]*256+iy[j+shift])*256;
                float col=0.f;
                #pragma unroll
                for(int i=0;i<K;++i) col+=r[ix[i+shift]]*x[i];
                row+=col*y[j];
            }
            v+=row*z[k];
        }
        return v;
    }
    extern "C" __global__ void resample(const float *a, const float *b, const float *c,
                                          const double *m, float *out) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        int z=i/65536, y=(i/256)%256, x=i%256;
        int X[6],Y[6],Z[6];
        float lx[2],ly[2],lz[2],bx[4],by[4],bz[4],sx[6],sy[6],sz[6];
        taps(m[0]*x+m[1]*y+m[2]*z+m[3],256,X,lx,bx,sx);
        taps(m[4]*x+m[5]*y+m[6]*z+m[7],256,Y,ly,by,sy);
        taps(m[8]*x+m[9]*y+m[10]*z+m[11],18,Z,lz,bz,sz);
        float Xl[6]={0,0,lx[0],lx[1],0,0};
        float Yl[6]={0,0,ly[0],ly[1],0,0};
        float Zl[6]={0,0,lz[0],lz[1],0,0};
        out[i+54*65536]=sample3<6>(a,X,Y,Z,sx,sy,Zl);
        out[i+72*65536]=sample3<6>(a,X,Y,Z,Xl,Yl,sz);
        out[i]=sample3<2>(a,X,Y,Z,lx,ly,lz);
        out[i+18*65536]=sample3<4>(b,X,Y,Z,bx,by,bz);
        out[i+36*65536]=sample3<6>(c,X,Y,Z,sx,sy,sz);
    }
    """,
        "resample",
    )

    def warp(images, m):
        out = cp.empty((5, 18, 256, 256), dtype=cp.float32)
        kernel((18 * 512,), (128,), (*images, cp.asarray(m), out))
        return out

    def coeff(a):
        return cp.asarray(spline_filter(a, order=3, mode="mirror").astype(np.float32))

    scores = []
    for k, rec in enumerate(geometries):
        z = get_stack4(rec["pid"], rec["seq"])
        x = z[1]
        mask = masks(x)[0]
        mask[:4] = mask[-4:] = False
        mask[:, :12] = mask[:, -12:] = mask[:, :, :12] = mask[:, :, -12:] = False
        out = {key: cp.zeros((5, 18, 256, 256), dtype=cp.float32) for key in ("direct", "composed")}
        for j, (direct, via) in enumerate(rec["maps"]):
            moving = z[j + 3].cpu().numpy()
            v = cp.asarray(moving)
            images = (v, coeff(moving), v)
            out["direct"] += warp(images, np.asarray(direct))
            out["composed"] += warp(images, np.asarray(via) @ np.asarray(rec["link"]))
        y = torch.as_tensor(
            np.concatenate([(arr[:3] / 3).clip(0, 1).get() for arr in out.values()]), device="cuda"
        )[:, mask]
        p = torch.cat([predict(x.cpu().numpy(), mask).float(), x[mask][None]])
        err = torch.stack([(p - target).square().mean(1, dtype=torch.float64) * 1e6 for target in y])
        scores.append(err.cpu().numpy())
        emit("Native", index=k, contrast=rec["seq"], n=int(mask.sum()), sec=round(time.time() - t0, 1))
    output(scan_key, scores)


with torch.inference_mode():
    evaluate_scans()
