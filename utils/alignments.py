import numpy as np


def hamming_distance(s, t):
    if len(s) != len(t):
        return None
    d = 0
    for i, j in enumerate(s):
        d += j != t[i]
    return d


def levenstein_distance(s, t, return_matrix=False):
    l = np.zeros((len(s) + 1, len(t) + 1))
    l[0, :] = range(len(t) + 1)
    l[:, 0] = range(len(s) + 1)
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            comparison = int(s[i - 1] != t[j - 1])
            l[i, j] = min([l[i - 1, j] + 1, l[i, j - 1] + 1, l[i - 1, j - 1] + comparison])
    if return_matrix:
        return l
    return l[-1, -1]


def needleman_wunch_matrix2strings(s, t, d):
    s_with_gap = -1
    t_with_gap = 1
    s_t_align = 0
    i = d.shape[0] - 1
    j = d.shape[1] - 1
    s_aligned = ""
    t_aligned = ""
    while i > 0 or j > 0:
        # print(i,j,t[j-1],s[i-1],d[i,j])
        if d[i, j] == s_with_gap:
            s_aligned = s[i - 1] + s_aligned
            t_aligned = "_" + t_aligned
            # print(s_aligned,t_aligned)
            i -= 1
        elif d[i, j] == t_with_gap:
            t_aligned = t[j - 1] + t_aligned
            s_aligned = "_" + s_aligned
            # print(s_aligned,t_aligned)
            j -= 1
        elif d[i, j] == s_t_align:
            s_aligned = s[i - 1] + s_aligned
            t_aligned = t[j - 1] + t_aligned
            # print(s_aligned,t_aligned)
            j -= 1
            i -= 1
    return s_aligned, t_aligned


def needleman_wunch(s, t, return_matrix=False):
    t_with_gap = 1
    s_with_gap = -1
    s_t_align = 0
    decision = [t_with_gap, s_with_gap, s_t_align]
    f = np.zeros((len(s) + 1, len(t) + 1))
    f[0, :] = range(len(t) + 1)
    f[:, 0] = range(len(s) + 1)
    f *= -1
    d = np.zeros((len(s) + 1, len(t) + 1))
    d[0, 1:] = t_with_gap
    d[1:, 0] = s_with_gap
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            comparison = int(s[i - 1] == t[j - 1])  # * 10
            options = [f[i, j - 1] - 1, f[i - 1, j] - 1, f[i - 1, j - 1] + comparison]
            f[i, j] = options[0]
            d[i, j] = t_with_gap
            for o, val in enumerate(options):
                if val > f[i, j]:
                    f[i, j] = val
                    d[i, j] = decision[o]
    if return_matrix:
        return f, d


def smith_waterman_matrix2strings(s, t, d, f):
    s_with_gap = -1
    t_with_gap = 1
    s_t_align = 0
    i, j = np.unravel_index(f.argmax(), f.shape)
    print(i, j)
    s_aligned = ""
    t_aligned = ""
    while i > 0 and j > 0:
        # print(i, j, t[j-1], s[i-1], d[i,j])
        if d[i, j] == s_with_gap:
            s_aligned = s[i - 1] + s_aligned
            t_aligned = "_" + t_aligned
            # print(s_aligned,t_aligned)
            i -= 1
        elif d[i, j] == t_with_gap:
            t_aligned = t[j - 1] + t_aligned
            s_aligned = "_" + s_aligned
            # print(s_aligned,t_aligned)
            j -= 1
        elif d[i, j] == s_t_align:
            s_aligned = s[i - 1] + s_aligned
            t_aligned = t[j - 1] + t_aligned
            # print(s_aligned,t_aligned)
            j -= 1
            i -= 1
    return s_aligned, t_aligned


def smith_waterman(s, t, return_matrix=False):
    t_with_gap = 1
    s_with_gap = -1
    s_t_align = 0
    decision = [t_with_gap, s_with_gap, s_t_align]
    f = np.zeros((len(s) + 1, len(t) + 1))
    d = np.zeros((len(s) + 1, len(t) + 1))
    d[0, 1:] = t_with_gap
    d[1:, 0] = s_with_gap
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            comparison = int(s[i - 1] == t[j - 1])
            options = [f[i, j - 1] - 1, f[i - 1, j] - 1, f[i - 1, j - 1] + comparison]
            f[i, j] = options[0]
            d[i, j] = t_with_gap
            for o, val in enumerate(options):
                if val > f[i, j]:
                    f[i, j] = val
                    d[i, j] = decision[o]
    if return_matrix:
        return f, d


if __name__ == "__main__":
    pass