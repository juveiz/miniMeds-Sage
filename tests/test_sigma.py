import pytest

from minimeds_sage import SigmaProtocol, TensorSpace


@pytest.fixture
def sigma():
    return SigmaProtocol(TensorSpace(q=101, n=6), l=5)


@pytest.mark.parametrize("ch", [0, 1])
def test_completeness(sigma, ch):
    sk, pk = sigma.keygen()
    cmt, state = sigma.commit(pk)
    resp = sigma.response(sk, state, ch)
    assert sigma.verify(pk, cmt, ch, resp)


def test_wrong_challenge_rejected(sigma):
    sk, pk = sigma.keygen()
    cmt, state = sigma.commit(pk)
    resp = sigma.response(sk, state, 1)
    assert not sigma.verify(pk, cmt, 0, resp)
