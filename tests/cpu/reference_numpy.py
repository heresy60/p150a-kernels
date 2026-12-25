import numpy as np
rng = np.random.default_rng(150)
def rand(*s):
    return rng.normal(size=s)
def tiles(n):
    return [slice(i, min(i+32,n)) for i in range(0,n,32)]
def same(a,b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
def near(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def finite(loss,args,grads):
    for j,grad in enumerate(grads):
        args = list(args)
        base = args[j]
        v = rand(*base.shape)
        step = 1e-5
        args[j] = base + step*v
        hi = loss(*args)
        args[j] = base - step*v
        lo = loss(*args)
        args[j] = base
        np.testing.assert_allclose((hi-lo)/(2*step), np.sum(grad*v),
                                   rtol=2e-6,atol=2e-6)
def tiled(m,w,read):
    out = np.zeros((m,w.shape[1]),dtype=w.dtype)
    for i in tiles(m):
        for k in tiles(len(w)):
            x = read(i,k)
            for j in tiles(w.shape[1]):
                out[i,j] += x @ w[k,j]
    return out
count = 0
for m in (1,31,32,33,96,97,257):
    for c in (32,64,128):
        a,b,w = [u.astype('f') for u in (rand(m,c),rand(m,2*c),rand(3*c,97))]
        ids = rng.permutation(3*c//32)
        idx = np.concatenate([np.arange(32*t,32*t+32) for t in ids])
        full = np.concatenate([a,b],axis=1)[:,idx].copy()
        def read(i,k):
            off = 32*ids[k.start//32]
            if off<c:
                return a[i,off:off+32].copy()
            return b[i,off-c:off-c+32].copy()
        same(tiled(m,w,read),tiled(m,w,lambda i,k:full[i,k].copy()))
        count += 1
print('16 tile permutations:',count)
x,z,w,v,g = rand(7,5),rand(7,3),rand(5,9),rand(3,9),rand(7,9)
def sumloss(x,w,z,v):
    return ((x@w + z@v)*g).sum()
near(x@w+z@v,np.c_[x,z]@np.r_[w,v])
finite(sumloss,[x,w,z,v],[g@w.T,x.T@g,g@v.T,z.T@g])
w2,g2 = rand(5,4),rand(7,4)
def multiloss(x,w,w2):
    return (x@w*g).sum() + (x@w2*g2).sum()
near(np.c_[x@w,x@w2],x@np.c_[w,w2])
finite(multiloss,[x,w,w2],[g@w.T+g2@w2.T,x.T@g,x.T@g2])
print('1 and 19: forward and directional derivatives OK')
for p,q,r,s in [(8,8,11,13),(3,2,7,5)]:
    t,scale = 9,-0.625
    a,b,x,g = rand(p,q),rand(r,s),rand(t,q,s),rand(t,p,r)
    def kronloss(x,a,b):
        y = x.reshape(t,-1) @ np.kron(a,b).T
        return scale*(y.reshape(g.shape)*g).sum()
    h = scale*g
    z = x @ b.T
    u = a.T @ h
    dx = u @ b
    da = (h @ z.transpose(0,2,1)).sum(0)
    db = (u.transpose(0,2,1) @ x).sum(0)
    near((a@z).reshape(t,-1),x.reshape(t,-1)@np.kron(a,b).T)
    finite(kronloss,[x,a,b],[dx,da,db])
    j = h@b
    v = a@x
    near(a@z,v@b.T)
    near(dx,a.T@j)
    near(da,(j@x.transpose(0,2,1)).sum(0))
    near(db,(h.transpose(0,2,1)@v).sum(0))
    for lo in range(0,s,4):
        col = slice(lo,min(s,lo+4))
        near(u@b[:,col],dx[:,:,col])
        near((u.transpose(0,2,1)@x[:,:,col]).sum(0),db[:,col])
    l,d = rand(r,3),rand(3,s)
    finite(lambda l,d:kronloss(x,a,l@d),[l,d],[db@d.T,l.T@db])
print('3 and 13: factor order, gradients and column ownership OK')
for rank in (8,16,32,64):
    h,b,g = rand(11,rank),rand(rank,13),rand(11,13)
    for scale in (0.,-0.5,1.25):
        finite(lambda h,b:scale*((h@b)*g).sum(),[h,b],
               [scale*(g@b.T),scale*(h.T@g)])
    b.fill(0)
    assert not (g@b.T).any() and (h.T@g).any()
print('5: dH and dB OK')
