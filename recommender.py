import json
from collections import Counter, defaultdict
import matplotlib.pyplot as plt


def load_sessions(path):
    sessions = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                sessions.append(json.loads(line))
    return sessions


def analyze_data(sessions):
    n_sessions = len(sessions)
    all_items = [item for s in sessions for item in s]
    unique_items = set(all_items)

    print(n_sessions)
    print(len(unique_items))

    lengths = [len(s) for s in sessions]
    print(sum(lengths) / len(lengths))
    print(min(lengths), max(lengths))

    item_counts = Counter(all_items)

    for item, cnt in item_counts.most_common(10):
        print(item, cnt)

    plt.figure()
    plt.hist(lengths, bins=30)
    plt.show()

    plt.figure()
    top_items = item_counts.most_common(50)
    plt.plot([cnt for _, cnt in top_items])
    plt.show()

    return item_counts


def train_test_split(sessions):
    return [s[:-1] for s in sessions], [s[-1] for s in sessions]


def build_transition_graph(train_sessions):
    transitions = defaultdict(Counter)

    for session in train_sessions:
        for i in range(len(session) - 1):
            transitions[session[i]][session[i + 1]] += 1

    probs = {}
    for item, counter in transitions.items():
        total = sum(counter.values())
        probs[item] = {nxt: cnt / total for nxt, cnt in counter.items()}

    return probs


class Recommender:
    def __init__(self, probs, popular):
        self.probs = probs
        self.popular = popular

    def recommend(self, last_item, k=10):
        if last_item in self.probs:
            items = sorted(self.probs[last_item].items(), key=lambda x: x[1], reverse=True)
            recs = [i for i, _ in items if i != last_item]
        else:
            recs = [i for i, _ in self.popular]

        result = []
        for i in recs:
            if i not in result:
                result.append(i)
            if len(result) == k:
                break

        return result


def hit_at_k(recommendations, true_items, k=10):
    hits = 0
    for recs, t in zip(recommendations, true_items):
        if t in recs[:k]:
            hits += 1
    return hits / len(true_items)


def main():
    sessions = load_sessions("sessions.jsonl")

    item_counts = analyze_data(sessions)

    train_sessions, test_targets = train_test_split(sessions)

    probs = build_transition_graph(train_sessions)

    popular = item_counts.most_common(100)

    model = Recommender(probs, popular)

    recommendations = []
    for s in train_sessions:
        recommendations.append(model.recommend(s[-1], 10))

    score = hit_at_k(recommendations, test_targets, 10)
    print(score)

    top10 = [i for i, _ in popular[:10]]
    baseline = [top10 for _ in train_sessions]
    baseline_score = hit_at_k(baseline, test_targets, 10)

    print(baseline_score)


if __name__ == "__main__":
    main()
