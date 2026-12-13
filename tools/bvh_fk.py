import sys, numpy as np
def load(path):
    lines = open(path).read().split('\n')
    joints=[]; stack=[]; i=0
    while not lines[i].strip().startswith('MOTION'):
        t=lines[i].split()
        if t and t[0] in ('ROOT','JOINT'):
            joints.append({'name':t[1],'parent':stack[-1] if stack else -1})
        elif t and t[0]=='End':
            joints.append({'name':joints[stack[-1]]['name']+'_end','parent':stack[-1],'end':True})
        elif t and t[0]=='{':
            stack.append(len(joints)-1)
        elif t and t[0]=='}':
            stack.pop()
        elif t and t[0]=='OFFSET':
            joints[-1]['off']=np.array(list(map(float,t[1:4])))
        elif t and t[0]=='CHANNELS':
            joints[-1]['ch']=t[2:]
        i+=1
    nf=int(lines[i+1].split()[1]); dt=float(lines[i+2].split()[2])
    data=np.array([list(map(float,l.split())) for l in lines[i+3:i+3+nf] if l.strip()])
    return joints,data,dt
def rot(axis,a):
    c,s=np.cos(a),np.sin(a); n=len(a); R=np.zeros((n,3,3))
    if axis=='X': R[:,0,0]=1;R[:,1,1]=c;R[:,1,2]=-s;R[:,2,1]=s;R[:,2,2]=c
    if axis=='Y': R[:,1,1]=1;R[:,0,0]=c;R[:,0,2]=s;R[:,2,0]=-s;R[:,2,2]=c
    if axis=='Z': R[:,2,2]=1;R[:,0,0]=c;R[:,0,1]=-s;R[:,1,0]=s;R[:,1,1]=c
    return R
def fk(joints,data):
    n=len(data); P={}; G={}; col=0
    for j,J in enumerate(joints):
        R=np.tile(np.eye(3),(n,1,1)); pos=np.tile(J.get('off',np.zeros(3)),(n,1))
        for c in J.get('ch',[]):
            v=data[:,col]; col+=1
            if c.endswith('position'): pos[:,'XYZ'.index(c[0])]=v if J['parent']<0 else v
            else: R=R@rot(c[0],np.deg2rad(v))
        if J['parent']<0: G[j]=R; P[j]=pos
        else:
            p=J['parent']; P[j]=P[p]+np.einsum('nij,nj->ni',G[p],pos); G[j]=G[p]@R
    names=[J['name'] for J in joints]
    return names,np.stack([P[j] for j in range(len(joints))],1)
if __name__=='__main__':
    joints,data,dt=load(sys.argv[1]); names,X=fk(joints,data)
    print(len(names),'joints', len(X),'frames dt',dt)
    print(names)
