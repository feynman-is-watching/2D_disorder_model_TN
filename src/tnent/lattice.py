from dataclasses import dataclass


@dataclass(frozen=True)
class Lattice:
    """L x L open square lattice. Site index s = L*row + col, rows/cols from 0."""

    L: int

    def __post_init__(self):
        if self.L < 2:
            raise ValueError("L must be >= 2")

    @property
    def N(self) -> int:
        return self.L * self.L

    def index(self, row: int, col: int) -> int:
        return row * self.L + col

    def coords(self, s: int) -> tuple[int, int]:
        return divmod(s, self.L)

    def bonds(self) -> list[tuple[int, int]]:
        """Nearest-neighbour bonds (i < j): all horizontal, then all vertical."""
        L = self.L
        hb = [(self.index(r, c), self.index(r, c + 1)) for r in range(L) for c in range(L - 1)]
        vb = [(self.index(r, c), self.index(r + 1, c)) for r in range(L - 1) for c in range(L)]
        return hb + vb

    def neighbors(self, s: int) -> list[int]:
        r, c = self.coords(s)
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.L and 0 <= cc < self.L:
                out.append(self.index(rr, cc))
        return out

    def degree(self, s: int) -> int:
        return len(self.neighbors(s))

    def sublattice(self, s: int) -> int:
        """0 for sublattice A ((row+col) even), 1 for B."""
        r, c = self.coords(s)
        return (r + c) % 2

    def pair(self) -> tuple[int, int]:
        """Bell-pair sites (a, b): a at row = col = (L-1)//2, b one column to the right.
        L=4: (1,1)-(1,2); L=5: (2,2)-(2,3)."""
        r = c = (self.L - 1) // 2
        return self.index(r, c), self.index(r, c + 1)

    def regions(self) -> dict[str, list[int]]:
        """Small regions around the pair used for GMN / QFI.
        pair : {a, b}
        tri  : {a, b, site above a}
        plaq : 2x2 plaquette {a, b, above a, above b}
        line4: horizontal line {left of a, a, b, right of b}
        """
        a, b = self.pair()
        ra, ca = self.coords(a)
        up_a = self.index(ra - 1, ca)
        up_b = self.index(ra - 1, ca + 1)
        left_a = self.index(ra, ca - 1)
        right_b = self.index(ra, ca + 2)
        return {
            "pair": [a, b],
            "tri": [a, b, up_a],
            "plaq": [a, b, up_a, up_b],
            "line4": [left_a, a, b, right_b],
        }

    def half_cut(self) -> tuple[list[int], list[int]]:
        """Vertical cut between the two pair columns: sites with col <= col_a | col > col_a.
        For L=4 this is an 8|8 cut; for L=5 it is 15|10. The cut separates a from b."""
        a, _ = self.pair()
        _, ca = self.coords(a)
        left = [s for s in range(self.N) if self.coords(s)[1] <= ca]
        right = [s for s in range(self.N) if self.coords(s)[1] > ca]
        return left, right
