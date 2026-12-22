from directme.mapping.scene_graph import SceneGraph
from directme.pipeline import DirectMe
from directme.storage.sqlite_store import SqliteSceneGraphStore
from directme.retrieval.reliability import position_as_of
from directme.eval.eval_ucsbench import prepare_question_evidence, build_question_prior


def test_new_graph_config_and_sqlite(tmp_path):
    graph = DirectMe.with_empty_graph().graph
    assert graph.reject_disjoint_tracks
    store = SqliteSceneGraphStore(tmp_path / "test.db")
    try:
        store.save(graph)
        assert store.load().reject_disjoint_tracks
    finally:
        store.close()


def test_causal_position_and_time_prompt():
    graph = SceneGraph()
    for t, x in [(12, .20), (10, .10), (14, .30), (45, .40)]:
        node, _ = graph.upsert_object(label="knife", p_world=[x, 0, 1], timestamp=t,
                                      frame_index=t, track_id="knife", attributes={"is_movable": True})
    assert position_as_of(node, 13)[0] == .2
    item = dict(question="Where did I put the knife?", question_timestamps=20,
                options={"A": "Left", "B": "Right"}, video_uid="dummy")
    kwargs = dict(clean_prior=True, enhanced_retrieval=True)
    new = prepare_question_evidence(graph, item, time_view_prior=True, paired_prompt=True, **kwargs)
    old = prepare_question_evidence(graph, item, time_view_prior=False, **kwargs)
    assert new["spatial_items"][0]["p_world"] == [.3, 0., 1.]
    assert "last seen 6s before" in new["prompt"]
    assert "final viewpoint" in new["prompt"]
    assert "last seen 6s before" not in old["prompt"]
    assert new["baseline_prompt"] == old["prompt"]
    assert "45s" not in new["prior_text"]
    assert new["frame_paths"] == old["frame_paths"]


def test_time_not_added_to_count():
    assert build_question_prior("Where are the bottles?", [], None, wants_count=True,
                                query_time_s=9) == build_question_prior(
        "Where are the bottles?", [], None, wants_count=True)


def test_elapsed_time_and_viewpoint():
    item = dict(label="Knife", color="red", first_seen_s=1816, last_seen_s=2043,
                obs_count=128, natural_language="front left", relation="left",
                reliability=.9, distance_m=2.2, match_type="semantic_match")
    text, _ = build_question_prior("Where is my red knife?", [item], None,
                                   query_time_s=2057, clean_prior=True)
    assert "2043s" in text and "14s before" in text
    assert "named reference object" in text
    assert "requested moment" in text
