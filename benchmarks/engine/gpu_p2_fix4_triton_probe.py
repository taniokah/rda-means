import triton
import triton.language as tl
@triton.jit
def audit_kernel(x, N:tl.constexpr, TAG:tl.constexpr):
    r=tl.arange(0,N)
    tl.store(x+r,tl.full((N,),TAG,tl.float32))
