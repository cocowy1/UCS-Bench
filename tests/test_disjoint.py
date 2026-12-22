from directme.mapping.scene_graph import SceneGraph


def put(graph, track, box, t=1):
    return graph.upsert_object(label="Bottle", p_world=[0, 0, 1], timestamp=t,
                               frame_index=t, track_id=track, bbox_xyxy=box)[0]


def test_same_frame_conflict_and_persistence():
    first, second = (0, 0, 10, 10), (15, 0, 25, 10)
    g = SceneGraph(reject_disjoint_tracks=True)
    a = put(g, "a", first)
    b = put(g, "b", second)
    assert a is not b
    assert put(g, "b", second, 2) is b
    assert SceneGraph.from_dict(g.to_dict()).reject_disjoint_tracks
    assert not SceneGraph.from_dict({}).reject_disjoint_tracks


def test_track_fast_path_cannot_override_disjoint_boxes():
    g = SceneGraph(reject_disjoint_tracks=True)
    a = put(g, "a", (0, 0, 10, 10))
    assert put(g, "b", (0, 0, 10, 10), 2) is a
    assert put(g, "a", (20, 0, 30, 10), 2) is not a


def test_legacy_and_missing_evidence():
    for enabled, box in [(False, (20, 0, 30, 10)), (True, None),
                         (True, (8, 0, 20, 10)), (True, (20, 0, 20, 10))]:
        g = SceneGraph(reject_disjoint_tracks=enabled)
        assert put(g, "a", (0, 0, 10, 10)) is put(g, "b", box)


def test_latest_compatible_track_wins_after_split():
    g = SceneGraph(reject_disjoint_tracks=True)
    old = put(g, "a", (0, 0, 10, 10))
    put(g, "b", (0, 0, 10, 10), 2)
    recent = put(g, "a", (20, 0, 30, 10), 2)
    assert old is not recent
    assert put(g, "a", (21, 0, 31, 10), 3) is recent


def test_box_continuity_requires_overlap_time_and_distance():
    for t, x, z, keep in [(2, 1, 1.7, True), (2, 8, 1.7, False),
                          (3, 1, 1.7, False), (2, 1, 2.5, False)]:
        graph = SceneGraph(reject_disjoint_tracks=True, merge_threshold_m=0.5)
        first = graph.upsert_object(label="testitem", p_world=[0, 0, 1], timestamp=1,
                                    frame_index=1, track_id="a", bbox_xyxy=(0, 0, 10, 10))[0]
        later = graph.upsert_object(label="testitem", p_world=[0, 0, z], timestamp=t,
                                    frame_index=t, track_id="a", bbox_xyxy=(x, 0, x+10, 10))[0]
        assert (first is later) == keep
