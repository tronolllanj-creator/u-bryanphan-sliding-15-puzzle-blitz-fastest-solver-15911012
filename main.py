# SECTION1
import os
import sys
import heapq
import base64
import lzma
from collections import deque

GROUPS = [[1, 2, 5, 6, 9], [3, 4, 7, 8, 12], [10, 11, 13, 14, 15], [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]

NB = ()
_nb_list = []
for r in range(4):
    for c in range(4):
        cell = r * 4 + c
        nbs = []
        if r > 0:
            nbs.append(cell - 4)
        if r < 3:
            nbs.append(cell + 4)
        if c > 0:
            nbs.append(cell - 1)
        if c < 3:
            nbs.append(cell + 1)
        _nb_list.append(tuple(nbs))
NB = tuple(_nb_list)

GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))

TILE = [()] + [[] for _ in range(15)]
for gi, grp in enumerate(GROUPS):
    for idx, t in enumerate(grp):
        shift = 20 * gi + 4 * idx
        TILE[t].append((gi, shift))
TILE = [tuple(x) for x in TILE]

LOWB = [0] * 4096
LOWM = [0] * 4096
HIP = [None] * 4096
for code in range(4096):
    p0 = code & 15
    p1 = (code >> 4) & 15
    p2 = (code >> 8) & 15
    LOWB[code] = (p0 * 15 + (p1 - (p0 < p1))) * 14 + (p2 - (p0 < p2) - (p1 < p2))
    LOWM[code] = (1 << p0) | (1 << p1) | (1 << p2)
    HIP[code] = (p0, p1, p2)

with open(os.path.join(os.path.dirname(__file__), 'table.txt'), 'rb') as f:
    table_data = base64.b64decode(f.read().strip())
raw_tabs = lzma.decompress(table_data, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_DELTA, "dist": 1}, {"id": lzma.FILTER_LZMA2, "dict_size": 1 << 26, "lc": 4, "lp": 0, "pb": 0, "mode": lzma.MODE_NORMAL, "nice_len": 273, "mf": lzma.MF_BT4}])

chunk_size = 5765760
TABS = [raw_tabs[i*chunk_size:(i+1)*chunk_size] for i in range(6)]
CACHE = bytearray(b"\xff") * (6 << 24)

def gval(gi, packed, blank):
    code = ((packed >> (20 * gi)) & 0xFFFFF) | (blank << 20)
    v = CACHE[(gi << 24) | code]
    if v != 255:
        return v
    low = code & 0xFFF
    p3, p4, p5 = HIP[code >> 12]
    mask = LOWM[low]
    r = LOWB[low] * 13 + (p3 - (mask & ((1 << p3) - 1)).bit_count())
    mask |= 1 << p3
    r = r * 12 + (p4 - (mask & ((1 << p4) - 1)).bit_count())
    mask |= 1 << p4
    r = r * 11 + (p5 - (mask & ((1 << p5) - 1)).bit_count())
    v = TABS[gi][r]
    CACHE[(gi << 24) | code] = v
    return v

WD = {}
start_a = sum(4 << (3 * (i * 4 + i)) for i in range(4))
start_key = start_a | (3 << 48)
WD[start_key] = 0
queue = deque([start_key])
while queue:
    key = queue.popleft()
    dist = WD[key]
    a = key & ((1 << 48) - 1)
    br = key >> 48
    for tr in (br - 1, br + 1):
        if 0 <= tr <= 3:
            for j in range(4):
                field_val = (a >> (3 * (tr * 4 + j))) & 7
                if field_val > 0:
                    na = a - (1 << (3 * (br * 4 + 3))) + (1 << (3 * (tr * 4 + 3))) - (1 << (3 * (tr * 4 + j))) + (1 << (3 * (br * 4 + j)))
                    nkey = na | (tr << 48)
                    if nkey not in WD:
                        WD[nkey] = dist + 1
                        queue.append(nkey)
# SECTION2
def heuristic(packed, blank, wdrow, wdcol):
    part0 = gval(0, packed, blank) + gval(1, packed, blank) + gval(2, packed, blank)
    part1 = gval(3, packed, blank) + gval(4, packed, blank) + gval(5, packed, blank)
    w = WD[wdrow | ((blank // 4) << 48)] + WD[wdcol | ((blank % 4) << 48)]
    return max(part0, part1, w)


def solve(board_list):
    board = sum(v << (4 * i) for i, v in enumerate(board_list))
    blank = board_list.index(0)
    packed = 0
    for i, t in enumerate(board_list):
        if t != 0:
            for gi, shift in TILE[t]:
                if ((packed >> shift) & 15) == 0:
                    packed |= (i & 15) << shift
    wdrow = 0
    wdcol = 0
    for i, t in enumerate(board_list):
        r, c = i // 4, i % 4
        if t == 0:
            wdrow += 1 << (3 * (r * 4 + 3))
            wdcol += 1 << (3 * (c * 4 + 3))
        else:
            gr, gc = (t - 1) // 4, (t - 1) % 4
            wdrow += 1 << (3 * (r * 4 + gr))
            wdcol += 1 << (3 * (c * 4 + gc))
    counter = 0
    init_h = heuristic(packed, blank, wdrow, wdcol)
    heap = [(init_h, 0, counter, board, blank, 16, packed, wdrow, wdcol)]
    best = {board: 0}
    while heap:
        f, neg_g, _, curr_board, curr_blank, prev_blank, curr_pk, curr_wdr, curr_wdc = heapq.heappop(
            heap
        )
        g = -neg_g
        if best.get(curr_board, 999) < g:
            continue
        if curr_board == GOAL:
            return g
        for nb in NB[curr_blank]:
            if nb == prev_blank:
                continue
            t = (curr_board >> (4 * nb)) & 15
            nboard = curr_board ^ (t << (4 * curr_blank)) ^ (t << (4 * nb))
            ng = g + 1
            if best.get(nboard, 999) <= ng:
                continue
            best[nboard] = ng
            npk = curr_pk
            for gi, shift in TILE[t]:
                npk = (npk & ~(15 << shift)) | (curr_blank << shift)
            nwdrow, nwdcol = curr_wdr, curr_wdc
            if nb // 4 != curr_blank // 4:
                gr = (t - 1) // 4
                nwdrow += (
                    -(1 << (3 * ((nb // 4) * 4 + gr)))
                    + (1 << (3 * ((curr_blank // 4) * 4 + gr)))
                    - (1 << (3 * ((curr_blank // 4) * 4 + 3)))
                    + (1 << (3 * ((nb // 4) * 4 + 3)))
                )
            else:
                gc = (t - 1) % 4
                nwdcol += (
                    -(1 << (3 * ((nb % 4) * 4 + gc)))
                    + (1 << (3 * ((curr_blank % 4) * 4 + gc)))
                    - (1 << (3 * ((curr_blank % 4) * 4 + 3)))
                    + (1 << (3 * ((nb % 4) * 4 + 3)))
                )
            counter = counter + 1
            nh = heuristic(npk, nb, nwdrow, nwdcol)
            heapq.heappush(
                heap,
                (
                    ng + nh,
                    -ng,
                    counter,
                    nboard,
                    nb,
                    curr_blank,
                    npk,
                    nwdrow,
                    nwdcol,
                ),
            )
    return -1
# SECTION3
def main():
    if len(sys.argv) >= 3:
        inpath, outpath = sys.argv[1], sys.argv[2]
    else:
        names = [n for n in os.listdir('/input') if n.endswith('.in')]
        inpath = '/input/' + names[0]
        os.makedirs('/output', exist_ok=True)
        outpath = '/output/' + names[0][:-3] + '.out'
    with open(inpath, 'r') as f:
        tokens = f.read().split()
    if not tokens:
        return
    ints = [int(t) for t in tokens]
    out_lines = []
    for i in range(0, len(ints), 16):
        board = ints[i:i+16]
        if len(board) < 16:
            break
        ans = solve(board)
        out_lines.append(str(ans))
    with open(outpath, 'w') as f:
        f.write('\n'.join(out_lines) + ('\n' if out_lines else ''))

if __name__ == '__main__':
    main()
