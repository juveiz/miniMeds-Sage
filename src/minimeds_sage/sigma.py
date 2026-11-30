from __future__ import annotations

from typing import TYPE_CHECKING

from sage.all import randint, vector

from .canonical import corank1_point, ecanon

if TYPE_CHECKING:
    from sage.structure.element import FieldElement

    from .isometry import Isometry
    from .params import TensorSpace
    from .tensor import Tensor

PublicKey = tuple["Tensor", "Tensor"]  # pk = (T0, T1)
Point = list["FieldElement"]  # a point of F_q^n


class SigmaProtocol:
    """miniMEDS basic Σ-protocol (Algorithm 8), with shortened walk parameter l."""

    def __init__(self, space: TensorSpace, l: int) -> None:
        self.space = space
        self.l = l

    def keygen(self) -> tuple[Isometry, PublicKey]:
        """Alg 8, I. KeyGen(): return (sk, pk) = ((A1, B1, C1), (T0, T1))."""
        T0 = self.space.random_tensor()
        phi = self.space.group.random_element()
        T1 = phi.act(T0)
        return phi, (T0, T1)

    def commit(self, pk: PublicKey, u1: Point | None = None) -> tuple[Tensor, Point]:
        """Alg 8, II. Commit(pk): return (cmt = T_C, prover state u1).

        If u1 is given (e.g. for cross-checks against C) no sampling or retry
        is done, and ValueError is raised when Ecanon returns ⊥.
        """
        T0, _ = pk
        if u1 is not None:
            res = ecanon(T0, vector(self.space.F, u1), self.l)
            if res is None:
                raise ValueError("Ecanon(T0, u1) = ⊥")
            return res[1], u1
        cmt = None
        while cmt is None:
            u1 = corank1_point(T0)
            cmt = ecanon(T0, u1, self.l)
        _, TC = cmt
        return (TC, u1)

    def challenge(self) -> int:
        """Alg 8, III. Challenge(): return a random bit ch."""
        return randint(0, 1)

    def response(self, sk: Isometry, state: Point, ch: int) -> Point:
        """Alg 8, IV. Response(sk, pk, cmt, ch): return resp = A_ch^{-1} · u1."""
        u1 = vector(self.space.F, state)
        return u1 if ch == 0 else sk.A.inverse() * u1  # A_0 = I

    def recompute_commitment(
        self, pk: PublicKey, ch: int, resp: Point
    ) -> Tensor | None:
        """Alg 8, V. lines 1-3: Ecanon(T_ch, resp)[2], or None (⊥)."""
        u_prime = vector(self.space.F, resp)
        res = ecanon(pk[ch], u_prime, self.l)
        return None if res is None else res[1]

    def verify(self, pk: PublicKey, cmt: Tensor, ch: int, resp: Point) -> bool:
        """Alg 8, V. Verify(pk, cmt, ch, resp): accept iff the recomputed commitment equals cmt."""
        return self.recompute_commitment(pk, ch, resp) == cmt
