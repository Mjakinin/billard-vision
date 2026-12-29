from types import SimpleNamespace

import numpy as np

from app.pool_colors import CLASSES, PoolColors, features, pocket_debris, proposals
from app.tracker import ShotAndPocketTracker
from scripts.train_pool_colors import eligible, improved, score, split


def test_reviewed_pool_only_and_no_holdout_reuse():
    def row(i, cls, mode="8ball", verified=True):
        return dict(game_mode=mode, verified=verified, frame_number=i, boxes=[dict(cls=c) for c in cls])
    meta = {str(i):row(i, ["solid_7","eight_8"]) for i in range(10)}
    meta.update(sn=row(11,["white"],"snooker"), pyr=row(12,["pyramid_white"],"pyramid"),
                bad=row(13,["white","white"]), draft=row(14,["white"],verified=False))
    rows, skipped = eligible(meta)
    assert len(rows)==10 and skipped==[13]
    tr,te=split(rows,None)
    active=SimpleNamespace(training=dict(tr).keys(),testing=dict(te).keys())
    more=rows+[(str(i),row(i,["white"])) for i in range(20,30)]
    tr2,te2=split(more,active)
    assert len(te2)==4 and set(dict(te2)).isdisjoint(active.training)
    assert set(dict(tr2)).isdisjoint(active.testing)


def test_pool_ranking_and_unique_proposals(tmp_path):
    xs = [features(np.full((48,48,3), c, np.uint8),24,24,16)
          for c in [(225,230,230),(15,15,12),(30,40,170)]]
    path=tmp_path/"pool_colors.npz"
    np.savez(path, classes=CLASSES, features=xs, labels=[0,8,3], training=["a"], testing=["b"])
    head=PoolColors(path)
    assert head.predict(xs).argmax(1).tolist()==[0,8,3]
    balls=[SimpleNamespace(x=x,y=20,radius=14,class_probs={"white":w,"stripe_9":1-w})
           for x,w in [(100,.97),(200,.62)]]
    assert [b["cls"] for b in proposals(balls)]==["white","stripe_9"]


def test_group_score_and_no_publish_on_tie_or_scratch_regression():
    boxes=[dict(cls="solid_1",x=20,y=20),dict(cls="white",x=40,y=40)]
    counts=score(boxes,[dict(cls="solid_5",x=21,y=22),boxes[1]])
    assert counts["groups"]==2 and counts["exact"]==1
    old=dict(exact=15,groups=21,balls=32,white=2,eight=2,perfect=0)
    assert not improved(old,old)
    assert not improved(old,dict(old,exact=22,white=1))
    assert not improved(old,dict(old,exact=22,eight=1))
    assert improved(old,dict(old,exact=22,groups=24))


def test_small_pocket_liner_keeps_real_eight_and_full_balls():
    pocket=SimpleNamespace(x=20,y=30,radius=16)
    frame=np.full((100,100,3), (30,40,68), np.uint8)
    assert pocket_debris(frame,40,30,13,[pocket])
    assert not pocket_debris(frame,40,30,16,[pocket])
    assert not pocket_debris(frame,80,30,13,[pocket])
    frame[:]=(12,17,19)
    assert not pocket_debris(frame,40,30,13,[pocket])


def test_stripe_can_rotate_without_stealing_distant_cue():
    tracker=ShotAndPocketTracker(game_mode="8ball")
    tr=SimpleNamespace(stable_color="stripe_9", is_locked=True, missed_frames=0, seen_frames=10,
                       x=100,y=250,belief={"stripe_9":1.0})
    det=SimpleNamespace(class_probs={"white":1.0},white_ratio=.92,x=112,y=250,radius=15)
    local=tracker._appearance_match_penalty(tr,det)
    det.x=190
    assert local < tracker._appearance_match_penalty(tr,det)
    det.x=112
    tr.missed_frames=2
    assert local < tracker._appearance_match_penalty(tr,det)
