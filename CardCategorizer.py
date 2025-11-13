from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

terms = [
    "acceleration", "absolute temperature", "adiabatic", "Albert Einstein", "angular momentum",
    "antimatter", "atomic nucleus", "Avogadro's number", "Bernoulli's principle", "black holes",
    "Bose-Einstein condensate", "Brownian motion", "buoyancy", "capacitance", "capacitor",
    "Carl Friedrich Gauss", "charge", "chaos", "convection", "cosine", "Curie", "current",
    "density", "diodes", "diffraction", "diffusion", "Doppler effect", "drag force", "e",
    "electric charge", "electric current", "electric field", "electrical resistance", "electrons",
    "energy", "Enrico Fermi", "enthalpy", "entropy", "Ernest Rutherford", "Erwin Schrodinger",
    "frequency", "friction", "frictional force", "general relativity", "Gibbs free energy",
    "gravity", "Hall effect", "Heisenberg uncertainty principle", "Higgs boson", "Hooke's Law",
    "ideal gas law", "inertia", "index of refraction", "Isaac Newton", "James Clerk Maxwell",
    "Johannes Kepler", "Josiah Willard Gibbs", "Kinetic Energy", "lasers", "lenses",
    "Ludwig Boltzmann", "magnetic field", "mass", "mass moment of inertia", "Max Planck",
    "Maxwell's demon", "Michael Faraday", "Michelson-Morley experiment", "moment of inertia",
    "momentum", "neutron", "neutrinos", "Niels Bohr", "Nikola Tesla", "nuclear fission",
    "nuclear fusion", "Ohm's law", "Paul Dirac", "pendulum", "photons", "photoelectric effect",
    "plasma", "Planck's constant", "potential energy", "power", "precession", "pressure", "proton",
    "quark", "redshift", "reflection", "refraction", "resistance", "resistors", "resonance",
    "Richard Feynman", "Rutherford gold foil experiment", "scattering", "second law of thermodynamics",
    "semiconductors", "simple harmonic oscillators", "Sir Isaac Newton", "Snell's law",
    "special relativity", "speed of light", "speed of sound", "spin", "spin angular momentum",
    "stress", "strong nuclear force", "superconductivity", "superconductors", "superfluidity",
    "temperature", "three", "time", "torque", "transistors", "two", "universal gravitational constant",
    "vectors", "velocity", "viscosity", "voltage", "volume", "waves", "wavelength", "weak force",
    "Werner Heisenberg", "work", "x-rays", "zero"
]

print("Encoding terms...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(terms)

# FORCE 6 CLUSTERS
k = 6
print(f"Clustering with K={k}...")
kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
labels = kmeans.fit_predict(embeddings)

# Create KMeans clusters
raw_clusters = [[] for _ in range(k)]
for term, label in zip(terms, labels):
    raw_clusters[label].append(term)

# Compute mean embeddings for clusters
cluster_embeddings = []
for i in range(k):
    idxs = [j for j in range(len(labels)) if labels[j] == i]
    mean_vec = np.mean(embeddings[idxs], axis=0)
    cluster_embeddings.append(mean_vec)

# Measure similarity between clusters
cluster_similarity = cosine_similarity(cluster_embeddings)
merged_labels = [None] * k
group_id = 0
assigned = set()

while len(assigned) < k:
    for i in range(k):
        if i in assigned:
            continue
        merged_labels[i] = group_id
        assigned.add(i)
        # Assign most similar unassigned cluster to same group
        similarities = [(j, cluster_similarity[i][j]) for j in range(k) if j != i and j not in assigned]
        if similarities:
            j_best = max(similarities, key=lambda x: x[1])[0]
            merged_labels[j_best] = group_id
            assigned.add(j_best)
        group_id += 1

# Group terms by condensed cluster
final_clusters = [[] for _ in range(group_id)]
for term, cluster_index in zip(terms, labels):
    final_group = merged_labels[cluster_index]
    final_clusters[final_group].append(term)

# Print condensed clusters
for i, cluster in enumerate(final_clusters):
    print(f"\nCondensed Cluster {i + 1}:")
    for term in cluster:
        print("  -", term)

# Plot
print("\nPlotting...")
pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings)
colors = plt.cm.get_cmap("tab10", group_id)

plt.figure(figsize=(14, 10))
for i in range(group_id):
    points = np.array([reduced_embeddings[j] for j in range(len(terms)) if merged_labels[labels[j]] == i])
    plt.scatter(points[:, 0], points[:, 1], label=f'Condensed {i+1}', color=colors(i))
    for j in range(len(terms)):
        if merged_labels[labels[j]] == i:
            plt.text(reduced_embeddings[j, 0], reduced_embeddings[j, 1], terms[j], fontsize=8)
plt.legend()
plt.title("Condensed Physics Terms Clustering")
plt.grid(True)
plt.show()
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

terms = [
    "acceleration", "absolute temperature", "adiabatic", "Albert Einstein", "angular momentum",
    "antimatter", "atomic nucleus", "Avogadro's number", "Bernoulli's principle", "black holes",
    "Bose-Einstein condensate", "Brownian motion", "buoyancy", "capacitance", "capacitor",
    "Carl Friedrich Gauss", "charge", "chaos", "convection", "cosine", "Curie", "current",
    "density", "diodes", "diffraction", "diffusion", "Doppler effect", "drag force", "e",
    "electric charge", "electric current", "electric field", "electrical resistance", "electrons",
    "energy", "Enrico Fermi", "enthalpy", "entropy", "Ernest Rutherford", "Erwin Schrodinger",
    "frequency", "friction", "frictional force", "general relativity", "Gibbs free energy",
    "gravity", "Hall effect", "Heisenberg uncertainty principle", "Higgs boson", "Hooke's Law",
    "ideal gas law", "inertia", "index of refraction", "Isaac Newton", "James Clerk Maxwell",
    "Johannes Kepler", "Josiah Willard Gibbs", "Kinetic Energy", "lasers", "lenses",
    "Ludwig Boltzmann", "magnetic field", "mass", "mass moment of inertia", "Max Planck",
    "Maxwell's demon", "Michael Faraday", "Michelson-Morley experiment", "moment of inertia",
    "momentum", "neutron", "neutrinos", "Niels Bohr", "Nikola Tesla", "nuclear fission",
    "nuclear fusion", "Ohm's law", "Paul Dirac", "pendulum", "photons", "photoelectric effect",
    "plasma", "Planck's constant", "potential energy", "power", "precession", "pressure", "proton",
    "quark", "redshift", "reflection", "refraction", "resistance", "resistors", "resonance",
    "Richard Feynman", "Rutherford gold foil experiment", "scattering", "second law of thermodynamics",
    "semiconductors", "simple harmonic oscillators", "Sir Isaac Newton", "Snell's law",
    "special relativity", "speed of light", "speed of sound", "spin", "spin angular momentum",
    "stress", "strong nuclear force", "superconductivity", "superconductors", "superfluidity",
    "temperature", "three", "time", "torque", "transistors", "two", "universal gravitational constant",
    "vectors", "velocity", "viscosity", "voltage", "volume", "waves", "wavelength", "weak force",
    "Werner Heisenberg", "work", "x-rays", "zero"
]

print("Encoding terms...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(terms)

best_score = -1
best_k = 0
best_labels = None
max_k = 10

print("Finding optimal number of clusters...")
for k in range(2, max_k + 1):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(embeddings)
    score = silhouette_score(embeddings, labels)
    if score > best_score:
        best_score = score
        best_k = k
        best_labels = labels

print(f"\nBest number of clusters: {best_k} (Silhouette Score: {best_score:.4f})")

clusters = [[] for _ in range(best_k)]
for term, label in zip(terms, best_labels):
    clusters[label].append(term)

for i, cluster in enumerate(clusters):
    print(f"\nCluster {i + 1}:")
    for term in cluster:
        print("  -", term)

print("\nPlotting...")
pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings)
colors = plt.cm.get_cmap("tab10", best_k)

plt.figure(figsize=(14, 10))
for i in range(best_k):
    points = np.array([reduced_embeddings[j] for j in range(len(terms)) if best_labels[j] == i])
    plt.scatter(points[:, 0], points[:, 1], label=f'Cluster {i+1}', color=colors(i))
    for j in range(len(terms)):
        if best_labels[j] == i:
            plt.text(reduced_embeddings[j, 0], reduced_embeddings[j, 1], terms[j], fontsize=8)
plt.legend()
plt.title("Physics Terms Clustering")
plt.grid(True)
plt.show()
