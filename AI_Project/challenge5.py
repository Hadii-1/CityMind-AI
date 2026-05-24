
import random
import math
from collections import Counter
import numpy as np

from city_graph import CityGraph
from challenge1_csp import CSPLayoutSolver
from challenge2_mst import MSTRoadBuilder
from challenge3_ga import run_ga
from challenge4 import simulate




class SimpleStandardScaler:
 
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def scale_features(features):
    scaler = SimpleStandardScaler()
    return scaler.fit_transform(features), scaler

class ScratchKMeans:

    def __init__(self, n_clusters=3, max_iter=100, n_init=8, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = float("inf")

    def _distance(self, a, b):
        return float(np.sqrt(np.sum((a - b) ** 2)))

    def _assign_labels(self, X, centroids):
        labels = []
        for row in X:
            distances = [self._distance(row, c) for c in centroids]
            labels.append(int(np.argmin(distances)))
        return labels

    def _compute_centroids(self, X, labels, rng):
        centroids = []
        for c in range(self.n_clusters):
            points = X[np.array(labels) == c]
            if len(points) == 0:
                centroids.append(X[rng.randrange(len(X))])
            else:
                centroids.append(points.mean(axis=0))
        return np.asarray(centroids, dtype=float)

    def _inertia(self, X, labels, centroids):
        total = 0.0
        for row, label in zip(X, labels):
            total += self._distance(row, centroids[label]) ** 2
        return total

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < self.n_clusters:
            raise ValueError("K-Means needs at least k data points.")

        best_labels = None
        best_centroids = None
        best_inertia = float("inf")

        for run in range(self.n_init):
            rng = random.Random(self.random_state + run)
            start_indices = rng.sample(range(len(X)), self.n_clusters)
            centroids = np.asarray([X[i] for i in start_indices], dtype=float)
            old_labels = None

            for _ in range(self.max_iter):
                labels = self._assign_labels(X, centroids)
                if labels == old_labels:
                    break
                old_labels = labels[:]
                centroids = self._compute_centroids(X, labels, rng)

            inertia = self._inertia(X, labels, centroids)
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centroids = centroids

        self.labels_ = best_labels
        self.cluster_centers_ = best_centroids
        self.inertia_ = best_inertia
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self._assign_labels(X, self.cluster_centers_)


def run_kmeans(scaled_features, k=3):
    model = ScratchKMeans(n_clusters=k, max_iter=100, n_init=8, random_state=42)
    model.fit(scaled_features)
    return model.labels_, model.cluster_centers_

class TreeNode:
    def __init__(self, *, prediction=None, feature_index=None, threshold=None,
                 left=None, right=None, samples=0, class_counts=None):
        self.prediction = prediction
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.samples = samples
        self.class_counts = class_counts or {}

    def is_leaf(self):
        return self.prediction is not None


class ScratchDecisionTreeClassifier:

    def __init__(self, max_depth=3, min_samples_split=6, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.root = None
        self.classes_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = list(y)
        self.classes_ = sorted(set(y))
        self.root = self._build(X, y, depth=0)
        return self

    def _majority_class(self, y):
        counts = Counter(y)
        # deterministic tie-break by class name
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def _gini(self, y):
        counts = Counter(y)
        n = len(y)
        if n == 0:
            return 0.0
        return 1.0 - sum((count / n) ** 2 for count in counts.values())

    def _best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_score = float("inf")
        parent_gini = self._gini(y)
        n_samples, n_features = X.shape

        for feature in range(n_features):
            values = sorted(set(float(v) for v in X[:, feature]))
            if len(values) <= 1:
                continue

            # Candidate thresholds are midpoints between consecutive values.
            thresholds = [(values[i] + values[i + 1]) / 2 for i in range(len(values) - 1)]
            for threshold in thresholds:
                left_y = [label for row, label in zip(X, y) if row[feature] <= threshold]
                right_y = [label for row, label in zip(X, y) if row[feature] > threshold]
                if not left_y or not right_y:
                    continue

                weighted = (len(left_y) / n_samples) * self._gini(left_y) + \
                           (len(right_y) / n_samples) * self._gini(right_y)

                if weighted < best_score:
                    best_score = weighted
                    best_feature = feature
                    best_threshold = threshold

        # No useful improvement.
        if best_feature is None or best_score >= parent_gini:
            return None, None
        return best_feature, best_threshold

    def _build(self, X, y, depth):
        counts = dict(Counter(y))
        majority = self._majority_class(y)

        if (depth >= self.max_depth or
            len(y) < self.min_samples_split or
            len(set(y)) == 1):
            return TreeNode(prediction=majority, samples=len(y), class_counts=counts)

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return TreeNode(prediction=majority, samples=len(y), class_counts=counts)

        left_indices = [i for i, row in enumerate(X) if row[feature] <= threshold]
        right_indices = [i for i, row in enumerate(X) if row[feature] > threshold]

        left_X = X[left_indices]
        right_X = X[right_indices]
        left_y = [y[i] for i in left_indices]
        right_y = [y[i] for i in right_indices]

        return TreeNode(
            feature_index=feature,
            threshold=threshold,
            left=self._build(left_X, left_y, depth + 1),
            right=self._build(right_X, right_y, depth + 1),
            samples=len(y),
            class_counts=counts,
        )

    def _predict_one(self, row, node):
        while not node.is_leaf():
            if row[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return [self._predict_one(row, self.root) for row in X]

    def score(self, X, y):
        preds = self.predict(X)
        if not y:
            return 0.0
        return sum(p == t for p, t in zip(preds, y)) / len(y)

    def get_depth(self):
        def depth(node):
            if node is None or node.is_leaf():
                return 0
            return 1 + max(depth(node.left), depth(node.right))
        return depth(self.root)

    def get_n_leaves(self):
        def leaves(node):
            if node is None:
                return 0
            if node.is_leaf():
                return 1
            return leaves(node.left) + leaves(node.right)
        return leaves(self.root)

    def export_rules(self, feature_names=None):
        feature_names = feature_names or ["feature_0", "feature_1"]
        lines = []

        def walk(node, indent=""):
            if node.is_leaf():
                lines.append(
                    f"{indent}-> predict {node.prediction} "
                    f"samples={node.samples} counts={node.class_counts}"
                )
                return
            name = feature_names[node.feature_index]
            lines.append(f"{indent}if {name} <= {node.threshold:.3f}:")
            walk(node.left, indent + "  ")
            lines.append(f"{indent}else:  # {name} > {node.threshold:.3f}")
            walk(node.right, indent + "  ")

        walk(self.root)
        return "\n".join(lines)


def train_decision_tree(scaled_features, risk_labels):
    model = ScratchDecisionTreeClassifier(max_depth=3, min_samples_split=6, random_state=42)
    model.fit(scaled_features, risk_labels)
    return model


def compute_features(graph):
    node_ids = []
    features = []
    for node in graph.get_nodes_by_type("Residential"):
        proximity = graph.bfs_distance(node.node_id, "Industrial")
        if proximity == float("inf"):
            proximity = 99
        node_ids.append(node.node_id)
        features.append([node.population_density, proximity])
    return node_ids, features


def label_clusters(features, cluster_labels, centroids=None):
    features_arr = np.asarray(features, dtype=float)
    cluster_scores = {}
    for cluster_id in sorted(set(cluster_labels)):
        indices = [i for i, c in enumerate(cluster_labels) if c == cluster_id]
        if not indices:
            cluster_scores[cluster_id] = 0
            continue
        cluster_features = features_arr[indices]
        mean_density = cluster_features[:, 0].mean()
        mean_proximity = cluster_features[:, 1].mean()
      
        cluster_scores[cluster_id] = mean_density - (mean_proximity * 10)

    sorted_clusters = sorted(cluster_scores, key=lambda c: cluster_scores[c], reverse=True)
    names = ["High", "Medium", "Low"]
    return {cluster: names[i] for i, cluster in enumerate(sorted_clusters)}


def generate_synthetic_crime_labels(node_ids, features, cluster_labels, cluster_to_risk):
    arr = np.asarray(features, dtype=float)
    density = arr[:, 0]
    proximity = arr[:, 1]

    d_norm = (density - density.min()) / max(1e-9, density.max() - density.min())
    
    p_norm = 1.0 - ((proximity - proximity.min()) / max(1e-9, proximity.max() - proximity.min()))

    cluster_bonus_map = {"High": 0.18, "Medium": 0.08, "Low": -0.04}
    labels = []
    incident_rates = {}

    for i, nid in enumerate(node_ids):
        cluster_risk = cluster_to_risk[cluster_labels[i]]
        rng = random.Random(1000 + nid)
        noise = rng.uniform(-0.14, 0.14)

        score = (0.52 * d_norm[i]) + (0.28 * p_norm[i]) + cluster_bonus_map[cluster_risk] + noise
        score = max(0.0, min(1.0, score))
        incidents = int(round(2 + score * 18 + rng.uniform(-2, 2)))
        incident_rates[nid] = max(0, incidents)

        if score >= 0.67:
            labels.append("High")
        elif score >= 0.40:
            labels.append("Medium")
        else:
            labels.append("Low")

    return labels, incident_rates


def train_test_split_simple(X, y, test_ratio=0.25, random_state=42):
    indices = list(range(len(y)))
    rng = random.Random(random_state)
    rng.shuffle(indices)
    test_size = max(1, int(len(indices) * test_ratio))
    test_idx = set(indices[:test_size])

    X_train, y_train, X_test, y_test = [], [], [], []
    for i, row in enumerate(X):
        if i in test_idx:
            X_test.append(row)
            y_test.append(y[i])
        else:
            X_train.append(row)
            y_train.append(y[i])
    return np.asarray(X_train), y_train, np.asarray(X_test), y_test


def predict_all_risk(model, scaler, node_ids, features):
    scaled = scaler.transform(features)
    labels = model.predict(scaled)
    return {node_id: label for node_id, label in zip(node_ids, labels)}

def update_graph_risk(graph, predictions):
    multiplier_map = {"High": 1.5, "Medium": 1.2, "Low": 1.0}
    risk_index_map = {"High": 0.9, "Medium": 0.55, "Low": 0.2}
    for node_id, label in predictions.items():
        graph.update_risk(node_id, label, multiplier_map.get(label, 1.0))
        graph.nodes[node_id].risk_index = risk_index_map.get(label, 0.0)


def deploy_police(graph, predictions, num_officers=10):
    by_risk = {
        "High": [nid for nid, label in predictions.items() if label == "High"],
        "Medium": [nid for nid, label in predictions.items() if label == "Medium"],
        "Low": [nid for nid, label in predictions.items() if label == "Low"],
    }
    weights = {"High": 3, "Medium": 2, "Low": 1}
    weighted_total = sum(len(by_risk[r]) * weights[r] for r in by_risk)
    if weighted_total == 0:
        return {"High": [], "Medium": [], "Low": []}

    raw_alloc = {r: num_officers * len(by_risk[r]) * weights[r] / weighted_total for r in by_risk}
    allocation = {r: int(math.floor(raw_alloc[r])) for r in by_risk}

 
    remaining = num_officers - sum(allocation.values())
    for r in sorted(by_risk, key=lambda k: raw_alloc[k] - allocation[k], reverse=True):
        if remaining <= 0:
            break
        allocation[r] += 1
        remaining -= 1

    deployment = {}
    for risk in ["High", "Medium", "Low"]:
        sorted_nodes = sorted(
            by_risk[risk],
            key=lambda nid: (graph.nodes[nid].population_density, graph.nodes[nid].risk_index),
            reverse=True,
        )
        deployment[risk] = sorted_nodes[:allocation[risk]]
    return deployment




def print_risk_map(graph):
    print("\n=== Crime Risk Map ===")
    print("! = High   ~ = Medium   . = Low\n")
    for row in range(graph.grid_size):
        line = ""
        for col in range(graph.grid_size):
            node = graph.get_node(row, col)
            if node.location_type == "Residential":
                line += {"High": "!", "Medium": "~", "Low": "."}.get(node.crime_risk_label, ".") + " "
            elif node.location_type == "Hospital":
                line += "H "
            elif node.location_type == "School":
                line += "S "
            elif node.location_type == "Industrial":
                line += "I "
            elif node.location_type == "PowerPlant":
                line += "P "
            elif node.location_type == "AmbulanceDepot":
                line += "A "
            else:
                line += "  "
        print(line)


def print_deployment(graph, deployment):
    print("\n=== Police Deployment ===")
    total = 0
    for risk_level in ["High", "Medium", "Low"]:
        nodes = deployment.get(risk_level, [])
        print(f"\n  {risk_level} Risk -- {len(nodes)} officer(s):")
        for nid in nodes:
            n = graph.nodes[nid]
            print(f"    Node {nid:>3} at ({n.row},{n.col}) density={n.population_density} risk={n.crime_risk_label}")
        total += len(nodes)
    print(f"\n  Total officers deployed: {total}")


def print_risk_summary(graph, predictions):
    print("\n=== Risk Level Summary ===")
    for label in ["High", "Medium", "Low"]:
        nodes = [nid for nid, l in predictions.items() if l == label]
        if nodes:
            avg_density = sum(graph.nodes[nid].population_density for nid in nodes) / len(nodes)
            print(f"  {label:>6}: {len(nodes):>3} nodes, avg density = {avg_density:.1f}")
        else:
            print(f"  {label:>6}:   0 nodes")


def print_decision_tree_rules(model, scaler):
    print("\n=== Decision Tree Rules (Scaled Feature Space) ===")
    print("density/proximity are standardized values: 0 means average.\n")
    print(model.export_rules(feature_names=["density", "proximity"]))




def run_challenge5(graph):
    print("\n=== Running Challenge 5: Crime Risk Prediction ===")

    print("\n  Step 1: Extracting features...")
    node_ids, features = compute_features(graph)
    if not node_ids:
        print("  ERROR: No Residential nodes found. Run Challenge 1 first.")
        return {}, {}, None, None

    print(f"  Found {len(node_ids)} Residential nodes")
    for i in range(min(3, len(node_ids))):
        print(f"    Node {node_ids[i]}: density={features[i][0]}, industrial_proximity={features[i][1]}")

    print("\n  Step 2: Scaling features...")
    scaled_features, scaler = scale_features(features)

    print("\n  Step 3: Running from-scratch K-Means (K=3)...")
    cluster_labels, centroids = run_kmeans(scaled_features, k=3)
    counts = [cluster_labels.count(i) for i in range(3)]
    print(f"  Cluster sizes: {counts}")

    print("\n  Step 4: Creating synthetic crime labels from city properties...")
    cluster_to_risk = label_clusters(features, cluster_labels, centroids)
    synthetic_labels, incident_rates = generate_synthetic_crime_labels(
        node_ids, features, cluster_labels, cluster_to_risk
    )
    print(f"  Cluster-to-risk hint: {cluster_to_risk}")
    print(f"  Synthetic labels: {dict(Counter(synthetic_labels))}")

    print("\n  Step 5: Training from-scratch Decision Tree...")
    X_train, y_train, X_test, y_test = train_test_split_simple(
        scaled_features, synthetic_labels, test_ratio=0.25, random_state=42
    )
    model = train_decision_tree(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"  Training accuracy: {train_acc * 100:.1f}%")
    print(f"  Test accuracy:     {test_acc * 100:.1f}%")
    print("  Note: accuracy is intentionally realistic, not forced to 100%.")
    print(f"  Tree depth: {model.get_depth()}")
    print(f"  Number of leaves: {model.get_n_leaves()}")

    print("\n  Step 6: Predicting risk labels for Residential nodes...")
    predictions = predict_all_risk(model, scaler, node_ids, features)
    pred_counts = dict(Counter(predictions.values()))
    print(f"  Final predictions: {pred_counts}")

    print("\n  Step 7: Updating shared graph with risk multipliers...")
    update_graph_risk(graph, predictions)
    print("  High -> 1.5, Medium -> 1.2, Low -> 1.0")

    print("\n  Step 8: Deploying 10 police officers...")
    deployment = deploy_police(graph, predictions, num_officers=10)
    print(f"  Officers deployed: {sum(len(v) for v in deployment.values())}")

    print_risk_summary(graph, predictions)
    print_risk_map(graph)
    print_deployment(graph, deployment)
    print_decision_tree_rules(model, scaler)


    model.incident_rates_ = incident_rates
    model.cluster_to_risk_ = cluster_to_risk
    return predictions, deployment, model, scaler


if __name__ == "__main__":
    graph = CityGraph()
    print("Running Challenge 1 (CSP Layout)...")
    CSPLayoutSolver(graph).solve()

    print("\nRunning Challenge 2 (MST Roads)...")
    MSTRoadBuilder(graph).build()

    predictions, deployment, model, scaler = run_challenge5(graph)

    print("\nRunning Challenge 3 (GA Ambulance Placement)...")
    best_chromosome, best_fitness, distance_cache = run_ga(graph)
    print(f"Ambulances: {best_chromosome}, worst-case weighted cost: {best_fitness}")

    print("\nRunning Challenge 4 (A* Emergency Routing)...")
    event_log = simulate(graph, num_steps=20, block_events={5: (16, 17), 10: (45, 46)}, max_civilians=5)
    print("\n=== Simulation Log ===")
    for entry in event_log:
        print(entry)
