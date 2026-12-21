"""Synthetic invariants for plane correction, independent of private room data."""
import numpy as np
from surface_cloud_geometry import classify, correct, fill_mesh, inside_polygon, plane_basis

floor={'normal':[0,0,1], 'center':[0,0,0],
       'vertices':[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]]}
points=np.array([[0,0,.10],[1,1,-.12],[0,0,.60],[3,0,.1],[0,0,.1],[0,0,.1],[1,0,.25]],dtype=np.float32)
normals=np.array([[0,0,1],[0,0,-1],[0,0,1],[0,0,1],[1,0,0],[0,0,0],[0,0,1]],dtype=np.float32)
labels,distance=classify(points,normals,[floor],.25)
assert labels.tolist()==[0,0,-1,-1,-1,-1,0],labels
out=correct(points,labels,distance,[floor],1,.25)
assert np.max(abs(out[:2,2]))<1e-7
assert np.array_equal(out[:,:2],points[:,:2]),'Tangential motion'
assert np.array_equal(out[2:],points[2:]),'Changed furniture, outside hull, normal rejection, or boundary'
assert np.array_equal(correct(points,labels,distance,[floor],0,.25),points)
assert np.array_equal(correct(points,labels,distance,[floor],1,.25,[]),points)
assert np.max(np.linalg.norm(out-points,axis=1))<=.25
reverse={**floor,'vertices':floor['vertices'][::-1]}
assert np.array_equal(classify(points,normals,[reverse],.25)[0],labels)
mesh=fill_mesh(floor,points[:2],np.array([[90,100,110],[90,100,110]]),.2)
assert np.isfinite(mesh['vertices']).all()
assert np.max(abs(mesh['vertices'][:,2]))<1e-7
c,n,basis,polygon=plane_basis(floor)
uv=np.einsum('ni,ij->nj',mesh['vertices']-c,basis)
assert inside_polygon(uv,polygon).all()
assert mesh['faces'].max()<len(mesh['vertices'])
assert np.all(mesh['colors']==[90,100,110])
print('PASS: normal/distance/hull gating; furniture and invalid normals unchanged; bounded normal-only displacement; zero/disabled identity; winding-independent and planar bounded fill.')
