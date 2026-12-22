import numpy as np
from directme.config import DirectMeConfig
from directme.geometry.poses import SE3
from directme.mapping.analysis import fusion_snapshot
from directme.mapping.offline_engine import OfflineMappingEngine
from directme.mapping.scene_graph import SceneGraph
from directme.mapping.voxel_map import VoxelMap
from directme.perception.base import VideoFrame, FramePerception, ChunkPerception, ObjectObservation


def frame(i, depth, color=0):
    return FramePerception(VideoFrame(i, i, image=np.full((3,3,3), color, np.uint8)), SE3.identity(),
                           np.array([[100,0,1],[0,100,1],[0,0,1.]]), np.full((3,3), depth, float))


def test_visibility():
    vox = VoxelMap(.03)
    graph = SceneGraph()
    def add(z, color=0, confidence=1, pose=SE3.identity()):
        vox.integrate(frame(0,z,color), pose, 2, confidence, graph)
    add(.5)
    add(.5, 100)
    assert len(vox.samples)==4 and np.allclose(vox.samples[:,3:], 50)
    for z in [.2,.2,1,0,1,np.nan,1]:
        add(z)
    add(1, confidence=.1)
    add(1, pose=SE3.from_translation([8,0,0]))
    add(1)
    assert vox.removed==0
    add(1)
    assert vox.removed==8 and np.allclose(vox.samples[:,2],2)


def test_motion_and_history(tmp_path):
    cfg=DirectMeConfig(run_dir=str(tmp_path))
    cfg.mapping.voxel_size_m=.03
    engine=OfflineMappingEngine(backend=None,config=cfg)
    def step(i,z,point=None):
        fp=frame(i,z)
        if point is not None:
            fp.objects=[ObjectObservation("cup","t1",p_cam=point)]
        engine.commit_perception([fp.frame],i,[],ChunkPerception(i,[fp]))
        return fusion_snapshot(engine.voxel_map,engine.graph.to_dict())
    first=step(0,1,[0,0,1])
    second=step(1,2,[0,0,2])
    node,=engine.graph.nodes.values()
    assert node.attributes["map_state"]=="moved"
    assert np.allclose(node.p_world,[0,0,2])
    assert len(first["objectHistory"][node.node_id]["observations"])==1
    assert len(second["objectHistory"][node.node_id]["observations"])==2
    step(2,1)
    step(3,1)
    assert node.attributes["map_state"]=="unseen"
    step(4,3)
    step(5,3)
    assert node.attributes["map_state"]=="vacated"
    for i in range(6,136):
        engine.graph.upsert_object(label="cup",track_id="t1",p_world=[0,0,2],p_cam=[0,0,2],
                                   timestamp=i,frame_index=i)
    assert len(node.observations)==132
    assert node.observations[0].p_world==[0,0,1]


def test_motion_gates():
    vox = VoxelMap(.03)
    graph = SceneGraph()
    for label in ("desk", "sofa", "cup"):
        node, _ = graph.upsert_object(label=label, track_id=label, p_world=[0,0,1], p_cam=[0,0,1],
                                      timestamp=0, frame_index=0)
        vox.free_nodes.add(node.node_id)
        obj = ObjectObservation(label, label)
        candidate = vox.motion_candidate(graph, obj, np.array([0,0,2]), 1)
        assert candidate is (node if label=="cup" else None)
    assert vox.motion_candidate(graph, obj, np.array([0,0,2]), 20) is None
    assert vox.motion_candidate(graph, obj, np.array([0,0,1.05]), 1) is None
    vox.free_nodes.clear()
    assert vox.motion_candidate(graph, obj, np.array([0,0,2]), 1) is None
