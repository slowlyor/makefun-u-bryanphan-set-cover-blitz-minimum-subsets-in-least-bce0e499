"""Exact minimum set cover for a batch of instances, least CPU.

Reads the single input file in MAKEFUN_INPUT_DIR (default /input) and
writes answers to the same-named .out file in MAKEFUN_OUTPUT_DIR
(default /output), one integer per instance: the fewest subsets whose
union is the whole universe {0..U-1}, or -1 when some element is in no
subset.

Method, per instance (subsets as Python int bitmasks):
  * drop empty, duplicate and dominated subsets;
  * repeatedly take every subset forced by an element only it covers;
  * lower bounds: the fewest largest subsets whose sizes reach the
    uncovered count, and a packing of elements no two of which share
    a subset (each packed element needs its own subset);
  * upper bound: one greedy cover;
  * if the bounds meet, done; otherwise a depth-first decision search
    for a cover of k subsets, k rising from the lower bound, branching
    on the uncovered element covered by the fewest subsets, candidates
    largest-gain first with dominated candidates dropped, pruned by
    the packing bound and a memo of uncovered sets already shown to
    need more than k subsets.
"""

import os


def solve_instance(u, masks):
    """Minimum number of masks covering all u bits, or -1."""
    full = (1 << u) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Dedupe, drop empty, largest first, drop dominated subsets (a
    # subset contained in another is never needed for a minimum).
    masks = sorted(set(masks), key=int.bit_count, reverse=True)
    masks = [m for m in masks if m]
    kept = []
    for m in masks:
        for big in kept:
            if m & ~big == 0:
                break
        else:
            kept.append(m)
    masks = kept

    # Forced subsets: an element in exactly one subset forces it.
    # All currently forced subsets are taken at once, then repeat.
    answer = 0
    uncovered = full
    while True:
        masks = [m & uncovered for m in masks]
        masks = [m for m in masks if m]
        if not uncovered:
            return answer
        deg = [0] * u
        owner = [-1] * u
        for i, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                deg[e] += 1
                owner[e] = i
                mm ^= b
        forced = set()
        mm = uncovered
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            if deg[e] == 1:
                forced.add(owner[e])
            mm ^= b
        if not forced:
            break
        for i in forced:
            uncovered &= ~masks[i]
            answer += 1
        masks = [m for i, m in enumerate(masks) if i not in forced]

    # Restriction may have created duplicates / dominated subsets.
    masks = sorted(set(masks), key=int.bit_count, reverse=True)
    kept = []
    for m in masks:
        for big in kept:
            if m & ~big == 0:
                break
        else:
            kept.append(m)
    ms = kept

    elem_subsets = [[] for _ in range(u)]
    for i, m in enumerate(ms):
        mm = m
        while mm:
            b = mm & -mm
            elem_subsets[b.bit_length() - 1].append(i)
            mm ^= b
    deg = [len(elem_subsets[e]) for e in range(u)]
    elems = [e for e in range(u) if (uncovered >> e) & 1]

    # Conflict mask per element: every element sharing a subset with
    # it, keyed by the element's bit for the packing loops.
    conflict = [0] * u
    for m in ms:
        mm = m
        while mm:
            b = mm & -mm
            conflict[b.bit_length() - 1] |= m
            mm ^= b
    conflict_bit = {1 << e: conflict[e] for e in elems}

    sizes = sorted((m.bit_count() for m in ms), reverse=True)
    max_size = sizes[0]

    # Lower bound from subset sizes.
    need = uncovered.bit_count()
    lb = 0
    total = 0
    for s in sizes:
        if total >= need:
            break
        total += s
        lb += 1

    # Lower bound from packings, two element orders.
    for order in (elems, sorted(elems, key=lambda e: deg[e])):
        avail = uncovered
        cnt = 0
        for e in order:
            if (avail >> e) & 1:
                cnt += 1
                avail &= ~conflict[e]
        if cnt > lb:
            lb = cnt

    # Upper bound: greedy cover.
    rest = uncovered
    ub = 0
    while rest:
        best = 0
        best_gain = -1
        for m in ms:
            g = (m & rest).bit_count()
            if g > best_gain:
                best_gain = g
                best = m
        rest &= ~best
        ub += 1
    if lb >= ub:
        return answer + ub

    # Branch-element choice: masks of elements grouped by degree, so
    # the least-covered uncovered element is a few big-int ops away.
    maxdeg = max(deg[e] for e in elems)
    deg_masks = [0] * (maxdeg + 1)
    for e in elems:
        deg_masks[deg[e]] |= 1 << e
    deg_list = [deg_masks[d] for d in range(2, maxdeg + 1) if deg_masks[d]]

    cand_masks = []
    for e in range(u):
        lst = [ms[i] for i in elem_subsets[e]]
        lst.sort(key=int.bit_count, reverse=True)
        cand_masks.append(tuple(lst))

    failed = {}

    def can_cover(rest, k, failed=failed, conflict_bit=conflict_bit,
                  ms=ms, max_size=max_size, deg_list=deg_list,
                  cand_masks=cand_masks):
        """True if rest can be covered by at most k subsets."""
        if not rest:
            return True
        if k == 0:
            return False
        seen = failed.get(rest)
        if seen is not None and seen >= k:
            return False
        cnt = rest.bit_count()
        if cnt > k * max_size:
            return False
        if k == 1:
            for m in ms:
                if m & rest == rest:
                    return True
            return False
        if cnt > k:
            # Packing bound: pairwise-incompatible elements each
            # need their own subset.
            avail = rest
            pc = 0
            while avail:
                b = avail & -avail
                pc += 1
                if pc > k:
                    return False
                avail &= ~conflict_bit[b]
        branch_e = -1
        for dm in deg_list:
            g = rest & dm
            if g:
                branch_e = (g & -g).bit_length() - 1
                break
        if branch_e < 0:
            branch_e = (rest & -rest).bit_length() - 1
        cands = [m & rest for m in cand_masks[branch_e]]
        cands.sort(key=int.bit_count, reverse=True)
        pruned = []
        for mr in cands:
            for big in pruned:
                if mr & ~big == 0:
                    break
            else:
                pruned.append(mr)
        for mr in pruned:
            if can_cover(rest & ~mr, k - 1):
                return True
        if failed.get(rest, -1) < k:
            failed[rest] = k
        return False

    k = lb
    while k < ub:
        if can_cover(uncovered, k):
            return answer + k
        k += 1
    return answer + ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for e in nums[pos:pos + k]:
                mask |= 1 << e
            pos += k
            masks.append(mask)
        out.append(str(solve_instance(u, masks)))
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


main()
