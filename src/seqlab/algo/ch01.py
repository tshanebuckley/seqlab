"""Chapter 1: where does replication begin? Counting words."""
from collections import Counter

from .core import any_order, dna, num, problem, rows, words


@problem("BA1A", "s s", num, lambda r, n: f"{dna(r, 30 * n)}\n{dna(r, 2)}",
         "Count how often `pattern` occurs in `text`. Occurrences may overlap.",
         "Python's str.count skips overlapping hits. Test every start position instead.", "O(n k)")
def count_pattern(text, pattern):
    return sum(text[i:i + len(pattern)] == pattern for i in range(len(text) - len(pattern) + 1))


@problem("BA1B", "s i", words, lambda r, n: f"{dna(r, 40 * n)}\n{r.randint(2, 4)}",
         "Return all words of length `k` that occur most often in `text`.",
         "One pass with a dictionary of counts is enough.", "O(n k)", any_order)
def frequent_words(text, k):
    counts = Counter(text[i:i + k] for i in range(len(text) - k + 1))
    top = max(counts.values())
    return sorted(w for w, c in counts.items() if c == top)


@problem("BA1C", "s", str, lambda r, n: dna(r, 12 * n), "Return the reverse complement of `text`.",
         "Complement each base, and read from the other end.", "O(n)")
def reverse_complement(text):
    return text[::-1].translate(str.maketrans("ACGT", "TGCA"))


@problem("BA1D", "s s", words, lambda r, n: f"{dna(r, 2)}\n{dna(r, 40 * n)}",
         "Return every 0-based position where `pattern` starts in `genome`.",
         "The same loop as BA1A, but keep the positions.", "O(n k)")
def find_pattern(pattern, genome):
    return [i for i in range(len(genome) - len(pattern) + 1) if genome.startswith(pattern, i)]


@problem("BA1E", "s iii", words, lambda r, n: f"{dna(r, 80 * n)}\n{r.randint(2, 4)} {r.randint(20, 40)} {r.randint(2, 4)}",
         "Return all `k`-long words that occur at least `t` times within some window of length `L`.",
         "Slide the window: one word leaves, one enters. Or keep the positions of each word and compare the i-th with the (i + t - 1)-th.",
         "O(n)", any_order)
def clumps(genome, k, L, t):
    seen, found = {}, set()
    for i in range(len(genome) - k + 1):
        w = genome[i:i + k]
        at = seen.setdefault(w, []); at.append(i)
        if len(at) >= t and i + k - at[-t] <= L:                 # last t copies fit into one window
            found.add(w)
    return sorted(found)


@problem("BA1F", "s", words, lambda r, n: dna(r, 60 * n),
         "Return all positions where the skew (#G - #C so far) is smallest. Position 0 is before the first base.",
         "Keep a running total. Update the list when you reach a new minimum.", "O(n)")
def minimum_skew(genome):
    skew, low, at = 0, 0, [0]
    for i, c in enumerate(genome, 1):
        skew += (c == "G") - (c == "C")
        if skew < low: low, at = skew, [i]
        elif skew == low: at.append(i)
    return at


def _pair(r, n):
    a = dna(r, 15 * n); return a + "\n" + "".join(c if r.random() < 0.7 else r.choice("ACGT") for c in a)


@problem("BA1G", "s s", num, _pair, "Count the positions at which two strings of equal length differ.",
         "zip walks along both strings at once.", "O(n)")
def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


@problem("BA1H", "s s i", words, lambda r, n: f"{dna(r, 5)}\n{dna(r, 50 * n)}\n{r.randint(1, 2)}",
         "Return every position where `pattern` occurs in `text` with at most `d` mismatches.",
         "BA1D with the test for equality replaced by a Hamming distance.", "O(n k)")
def approximate_matches(pattern, text, d):
    k = len(pattern)
    return [i for i in range(len(text) - k + 1) if hamming(text[i:i + k], pattern) <= d]


def _mis(r, n): return f"{dna(r, 30 * n)}\n{r.randint(3, 5)} {r.randint(1, 2)}"


@problem("BA1I", "s ii", words, _mis,
         "Return the `k`-long words with the most occurrences when up to `d` mismatches are allowed.",
         "Turn the problem round: each word in the text adds one to all of its neighbours. The best word need not occur itself.",
         "O(n · size of a neighbourhood)", any_order)
def frequent_words_mismatches(text, k, d):
    counts = Counter()
    for i in range(len(text) - k + 1):
        counts.update(neighbors(text[i:i + k], d))
    top = max(counts.values())
    return sorted(w for w, c in counts.items() if c == top)


@problem("BA1J", "s ii", words, _mis,
         "As BA1I, but count a word together with its reverse complement.",
         "Every word in the text now votes for its own neighbours and for those of its reverse complement.",
         "O(n · size of a neighbourhood)", any_order)
def frequent_words_both_strands(text, k, d):
    counts = Counter()
    for i in range(len(text) - k + 1):
        w = text[i:i + k]
        counts.update(neighbors(w, d)); counts.update(neighbors(reverse_complement(w), d))
    top = max(counts.values())
    return sorted(w for w, c in counts.items() if c == top)


@problem("BA1K", "s i", words, lambda r, n: f"{dna(r, 30 * n)}\n{r.randint(1, 3)}",
         "Return the counts of all 4^k words of length `k`, in alphabetical order.",
         "A word is a number in base 4 (see BA1L), so it can index a list directly.", "O(n k + 4^k)")
def frequency_array(text, k):
    counts = [0] * 4**k
    for i in range(len(text) - k + 1):
        counts[pattern_to_number(text[i:i + k])] += 1
    return counts


@problem("BA1L", "s", num, lambda r, n: dna(r, 4 + n), "Return the rank of `pattern` among all words of its length, in alphabetical order.",
         "Read the word as a number in base 4, with A=0, C=1, G=2, T=3.", "O(k)")
def pattern_to_number(pattern):
    number = 0
    for c in pattern: number = 4 * number + "ACGT".index(c)
    return number


@problem("BA1M", "i i", str, lambda r, n: f"{r.randrange(4**(3 + n))}\n{3 + n}", "The inverse of BA1L: return the word of length `k` with rank `index`.",
         "Divide by 4 again and again. The remainders are the letters, last letter first.", "O(k)")
def number_to_pattern(index, k):
    word = ""
    for _ in range(k): index, digit = divmod(index, 4); word = "ACGT"[digit] + word
    return word


@problem("BA1N", "s i", rows, lambda r, n: f"{dna(r, 3 + min(n, 3))}\n{r.randint(1, 2)}",
         "Return all words that differ from `pattern` at no more than `d` positions, including itself.",
         "Recursion: take the neighbours of the suffix. If one still has mismatches to spare, any first letter will do.",
         "O(size of the answer · k)", any_order)
def neighbors(pattern, d):
    if d == 0: return {pattern}
    if len(pattern) == 1: return set("ACGT")
    out = set()
    for s in neighbors(pattern[1:], d):
        out |= {c + s for c in "ACGT"} if hamming(s, pattern[1:]) < d else {pattern[0] + s}
    return out
