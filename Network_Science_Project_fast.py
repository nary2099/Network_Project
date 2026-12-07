#!/usr/bin/env python
# coding: utf-8

# # Why more social interactions lead to more polarization in societies (2025): replication
# 
# Model: Poissonian small-world network, `G = 9` binary opinions per node, Metropolis opinion flips driven by cognitive dissonance, and a fraction `gamma` of fixed influencers.
# 
# Opinions are stored as an `(N, G)` int8 matrix. The inner flip loop is compiled with **Numba** on a CSR copy of the graph (the graph is fixed during the dynamics).

# In[ ]:


import networkx as nx
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import pandas as pd
import time
from joblib import Parallel, delayed 
import os
import re
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'
np.random.seed(42)
n_cores = 54


# ## 1. Network generation

# In[9]:


def create_poissonian_ring(N, lam, seed=None):
    rng = np.random.default_rng(seed)

    # Sample desired degrees
    desired_degrees = rng.poisson(lam, N)

    # Adjacency sets
    adjacency = {i: set() for i in range(N)}

    # Random processing order
    for i in rng.permutation(N):
        d = desired_degrees[i]
        k = 1

        while len(adjacency[i]) < d:
            neighbor1 = (i + k) % N
            neighbor2 = (i - k) % N

            if (len(adjacency[i]) < d and
                    len(adjacency[neighbor1]) < desired_degrees[neighbor1]):
                adjacency[i].add(neighbor1)
                adjacency[neighbor1].add(i)

            if (len(adjacency[i]) < d and
                    len(adjacency[neighbor2]) < desired_degrees[neighbor2]):
                adjacency[i].add(neighbor2)
                adjacency[neighbor2].add(i)

            k += 1

            if k > N // 2:
                break

    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in adjacency[i]:
            G.add_edge(i, j)

    return G


def create_poissonian_small_world(N, lam, epsilon, seed=None):
    rng = np.random.default_rng(seed)

    G = create_poissonian_ring(N, lam, seed=seed)

    # Rewire each original undirected edge at most once
    edges = list(G.edges())

    for u, v in edges:
        if rng.random() < epsilon:
            # rejection sampling instead of building an O(N) candidates list
            for _ in range(100):
                new_neighbor = int(rng.integers(N))
                if new_neighbor != u and not G.has_edge(u, new_neighbor):
                    G.remove_edge(u, v)
                    G.add_edge(u, new_neighbor)
                    break

    # Connect disconnected components
    components = list(nx.connected_components(G))
    components.sort(key=len, reverse=True)

    if len(components) > 1:
        main_component = components[0]

        for component in components[1:]:
            u = next(iter(main_component))
            v = next(iter(component))
            G.add_edge(u, v)
            main_component.update(component)

    return G


# ## 2. Opinion initialisation

# In[10]:


def opinion_dynamics(graph, num_opinions=9, gamma=0.02):
    num_nodes = len(graph.nodes)
    num_influencers = round(num_nodes * gamma)
    influencers = np.random.choice(num_nodes, num_influencers, replace=False)
    np.random.shuffle(influencers)
    half = num_influencers // 2

    positive_influencers = influencers[:half]
    negative_influencers = influencers[half:]

    # (num_nodes, num_opinions) array: opinions[node] is that node's opinion vector
    opinions = np.random.choice(np.array([1, -1], dtype=np.int8),
                                size=(num_nodes, num_opinions))
    opinions[positive_influencers] = 1
    opinions[negative_influencers] = -1

    return opinions, set(influencers.tolist())


# ## 3. Numba kernel
# 
# * `to_csr` turns the networkx graph into two flat arrays (`indptr`, `indices`) that Numba can use.
# * `sweep` performs `n_flips` Metropolis flip attempts **in place**. Flipping opinion `idx` of a node changes its shared-opinion count with each neighbour by exactly ±1, so ΔH is a sum of per-neighbour terms and no temporary vector is needed.
# * Numba has its own RNG state, so `seed_numba` seeds it separately.

# In[11]:


def to_csr(G):
    A = nx.to_scipy_sparse_array(G, format='csr')
    return A.indptr.astype(np.int64), A.indices.astype(np.int64)


@nb.njit(cache=False)
def seed_numba(s):
    np.random.seed(s)


@nb.njit(cache=False, inline='always')
def _h(a, alpha):
    # one neighbour's contribution to the node's cognitive dissonance
    if a > 0:
        return -alpha * a
    if a < 0:
        return (1.0 - alpha) * a
    return 0.0


@nb.njit(cache=False)
def sweep(opinions, indptr, indices, is_infl, n_flips, beta, alpha):
    N, G = opinions.shape
    for _ in range(n_flips):
        node = np.random.randint(N)
        if is_infl[node]:
            continue
        s, e = indptr[node], indptr[node + 1]
        if s == e:
            continue

        idx = np.random.randint(G)
        old = opinions[node, idx]


        dH = 0.0
        for p in range(s, e):
            j = indices[p]
            shared = 0
            for g in range(G):
                if opinions[node, g] == opinions[j, g]:
                    shared += 1
            a_old = 2.0 * shared / G - 1.0
            da = -2.0 / G if opinions[j, idx] == old else 2.0 / G
            if a_old > 0:                 # friend before the flip
                dH += -alpha * da
            else:                         # enemy before the flip
                dH += (1.0 - alpha) * da

        # Metropolis acceptance
        if dH <= 0 or np.random.random() < np.exp(-beta * dH):
            opinions[node, idx] = -old


# ## 4. Metrics

# In[12]:


def edge_alignments(edges, opinions):
    num_opinions = opinions.shape[1]
    shared = np.sum(opinions[edges[:, 0]] == opinions[edges[:, 1]], axis=1)
    return 2 * (shared / num_opinions) - 1


def polarisation(opinions):
    # exact variance of a_ij over all pairs of nodes (includes i=j, negligible for large N)
    s = opinions.astype(np.float64)
    G = s.shape[1]
    m = s.mean(axis=0)               # mean of each opinion across nodes
    C = s.T @ s / len(s)             # G x G second-moment matrix
    return (C**2).sum() / G**2 - ((m @ m) / G)**2


def friends_or_enemies(edges, opinions):
    a = edge_alignments(edges, opinions)
    return edges[a > 0], edges[a < 0]


# ## 5. Experiment

# In[13]:


def experiment(graph, timesteps=2000, convergence_criteria=1e-4, beta=2.7, alpha=0.5, epsilon=0.175, graph_seed=42, verbose=True, gamma=0.02, csv_path=None):
    G = graph
    num_nodes = G.number_of_nodes()
    opinions, influencers = opinion_dynamics(G, gamma=gamma)
    num_opinion_flips = num_nodes * opinions.shape[1]   # one sweep
    edges = np.array(G.edges())                         # fixed during the dynamics

    # one-time conversions for Numba
    indptr, indices = to_csr(G)
    is_infl = np.zeros(num_nodes, dtype=np.bool_)
    is_infl[list(influencers)] = True
    seed_numba(graph_seed)

    history = [polarisation(opinions)]
    calm = 0

    for t in range(timesteps):
        sweep(opinions, indptr, indices, is_infl, num_opinion_flips, beta, alpha)
        history.append(polarisation(opinions))

        if verbose and t % 100 == 0:
            print(f'Timestep: {t}\nPolarisation: {history[-1]}\n')

        # stop after 3 consecutive small changes (Metropolis is noisy)
        calm = calm + 1 if abs(history[-1] - history[-2]) < convergence_criteria else 0
        if calm >= 3:
            break

    positive_edges, negative_edges = friends_or_enemies(edges, opinions)
    k_positive = 2 * (len(positive_edges) / num_nodes)   # mean number of positive ties

    if csv_path is not None: 
        pd.DataFrame({'timestep': range(len(history)), 
                      'polarisation': history}).to_csv(csv_path, index=False)
    return history


# ## 6. Sweep over the mean number of close ties λ
# 
# The empirical λ values in the paper fall roughly between 2 and 5 (see the table in section 8). Set `NUM_NODES = 10**5` for the full-size run; at 10⁴ nodes it takes seconds per λ.

# In[14]:


def run_lambda(lam, epsilon=0.175, gamma=0.02, N=10**5, burn=400, avg=200, seed=42,
               block=100, tol=0.005, max_blocks=40):
    np.random.seed(seed)
    G = create_poissonian_small_world(N, lam, epsilon, seed)
    opinions, influencers = opinion_dynamics(G, gamma=gamma)
    edges = np.array(G.edges())
    indptr, indices = to_csr(G)
    is_infl = np.zeros(N, dtype=np.bool_)
    is_infl[list(influencers)] = True
    seed_numba(seed)
    n = N * opinions.shape[1]

    # 1. fixed minimum burn-in
    for _ in range(burn):
        sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)

    # 2. adaptive part: keep going in blocks until two consecutive blocks agree
    prev, extra = None, 0
    for _ in range(max_blocks):
        vals = []
        for t in range(block):
            sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)
            if t % 10 == 0:
                vals.append(polarisation(opinions))
        extra += block
        cur = np.mean(vals)
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur

    # 3. measurement window (unchanged)
    psi = []
    for t in range(avg):
        sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)
        if t % 5 == 0:
            psi.append(polarisation(opinions))

    pos, _ = friends_or_enemies(edges, opinions)
    return {'lambda': lam, 'gamma': gamma,
            'psi_steady_mean': float(np.mean(psi)),
            'psi_std': float(np.std(psi)),
            'k_positive': 2 * len(pos) / N,
            'sweeps_total': burn + extra + avg}


# Epsilon = 0.175

# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.02

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: 0.175')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

infl_175 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
infl_175.to_csv('epsilons/infl_0175.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: 0.175')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

no_175 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
no_175.to_csv('epsilons/no_175.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# Epsilon = 0.1

# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.02
epsilon = 0.1

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

infl_1 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
infl_1.to_csv('epsilons/infl_1.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
infl_1


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0
epsilon = 0.1

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

no_1 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
no_1.to_csv('epsilons/no_1.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
no_1


# Epsilon = 0.25

# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.02
epsilon = 0.25

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

infl_25 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
infl_25.to_csv('epsilons/infl_25.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
infl_25


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0
epsilon = 0.25

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

no_25 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
no_25.to_csv('epsilons/no_25.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
no_25


# Epsilon = 0.5

# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.02
epsilon = 0.5

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

infl_5 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
infl_5.to_csv('epsilons/infl_5.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0
epsilon = 0.5

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

no_5 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
no_5.to_csv('epsilons/no_5.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# Epsilon = 0.75

# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.02
epsilon = 0.75

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

infl_75 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
infl_75.to_csv('epsilons/infl_75.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0
epsilon = 0.75

print(f'Using {n_cores} cores, {len(lams)} λ values, epsilon: {epsilon}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda)(lam, gamma=GAMMA, epsilon=epsilon) for lam in lams)

rows = []
for r in jobs:                                   # each result arrives as soon as it finishes
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

no_75 = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
no_75.to_csv('epsilons/no_75.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')


# In[8]:


one = pd.read_csv('epsilons/infl_1.csv')
osf = pd.read_csv('epsilons/infl_175.csv')
tf = pd.read_csv('epsilons/infl_25.csv')
f = pd.read_csv('epsilons/infl_5.csv')
sf = pd.read_csv('epsilons/infl_75.csv')


k = one['k_positive']

plt.figure(figsize=(10, 10))
plt.title('Poissonian Graphs with different Epsilons — Influencers')

plt.plot(k, one['psi_steady_mean'], label=0.1)
plt.plot(k, osf['psi_steady_mean'], label='0.175 (original)')
plt.plot(k, tf['psi_steady_mean'], label=0.25)
plt.plot(k, f['psi_steady_mean'], label=0.5)
plt.plot(k, sf['psi_steady_mean'], label=0.75)

plt.xlabel('k${^+}$')
plt.ylabel('psi steady mean')
plt.legend()
plt.savefig('epsilons/infl.png')


# In[9]:


one = pd.read_csv('epsilons/no_1.csv')
osf = pd.read_csv('epsilons/no_175.csv')
tf = pd.read_csv('epsilons/no_25.csv')
f = pd.read_csv('epsilons/no_5.csv')
sf = pd.read_csv('epsilons/no_75.csv')

plt.figure(figsize=(10, 10))
plt.title('Poissonian Graphs with different Epsilons — No Influencers')

plt.plot(k, one['psi_steady_mean'], label=0.1)
plt.plot(k, osf['psi_steady_mean'], label='0.175 (original)')
plt.plot(k, tf['psi_steady_mean'], label=0.25)
plt.plot(k, f['psi_steady_mean'], label=0.5)
plt.plot(k, sf['psi_steady_mean'], label=0.75)

plt.xlabel('k${^+}$')
plt.ylabel('psi steady mean')
plt.legend()
plt.savefig('epsilons/no_infl.png')


# ## 6.2 Mathematical Graphs

# In[ ]:


def run_lambda_erdos(lam, gamma=0.02, N=10**5, burn=400, avg=200, seed=42,
               block=100, tol=0.005, max_blocks=40):
    G = nx.fast_gnp_random_graph(N, lam / (N - 1), seed=seed)   # same kind of graph, built in ~0.5 s
    lcc = max(nx.connected_components(G), key=len)              # drop isolated nodes / small pieces
    G = nx.convert_node_labels_to_integers(G.subgraph(lcc).copy())
    N = G.number_of_nodes()                                     # actual size after dropping them

    np.random.seed(seed)
    opinions, influencers = opinion_dynamics(G, gamma=gamma)
    edges = np.array(G.edges(), dtype=np.int64).reshape(-1, 2)
    indptr, indices = to_csr(G)
    is_infl = np.zeros(N, dtype=np.bool_)
    is_infl[list(influencers)] = True
    seed_numba(seed)
    n = N * opinions.shape[1]

    # 1. fixed minimum burn-in
    for _ in range(burn):
        sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)

    # 2. adaptive part: keep going in blocks until two consecutive blocks agree
    prev, extra = None, 0
    for _ in range(max_blocks):
        vals = []
        for t in range(block):
            sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)
            if t % 10 == 0:
                vals.append(polarisation(opinions))
        extra += block
        cur = np.mean(vals)
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur

    # 3. measurement window (unchanged)
    psi = []
    for t in range(avg):
        sweep(opinions, indptr, indices, is_infl, n, 2.7, 0.5)
        if t % 5 == 0:
            psi.append(polarisation(opinions))

    pos, _ = friends_or_enemies(edges, opinions)
    return {'lambda': lam, 'gamma': gamma,
            'psi_steady_mean': float(np.mean(psi)),
            'psi_std': float(np.std(psi)),
            'k_positive': 2 * len(pos) / N,
            'sweeps_total': burn + extra + avg}


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.2

print(f'Using {n_cores} cores, {len(lams)} λ values: {list(lams)}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda_erdos)(lam, gamma=GAMMA, N=10**5) for lam in lams)

rows = []
for r in jobs:                                   
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

erdos_infl = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
erdos_infl.to_csv('erdos/erdos_infl.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
erdos_infl


# In[ ]:


start = time.perf_counter()
lams = np.round(np.arange(4, 20.1, 0.1), 3)
GAMMA = 0.0

print(f'Using {n_cores} cores, {len(lams)} λ values: {list(lams)}')
print(f'First running: {list(lams[:n_cores])}\n', flush=True)

jobs = Parallel(n_jobs=n_cores, return_as='generator_unordered')(
    delayed(run_lambda_erdos)(lam, gamma=GAMMA, N=10**5) for lam in lams)

rows = []
for r in jobs:                                   
    rows.append(r)
    done = {row['lambda'] for row in rows}
    left = [l for l in lams if l not in done]
    mins = (time.perf_counter() - start) / 60
    print(f"✓ λ = {r['lambda']:.2f}  ψ = {r['psi_steady_mean']:.4f}  "
          f"k⁺ = {r['k_positive']:.3f}   [{len(rows)}/{len(lams)} done, {mins:.1f} min]")
    if left:
        print(f"  still running / queued: {left[:n_cores]}{' …' if len(left) > n_cores else ''}",
              flush=True)

erdos_no = pd.DataFrame(rows).sort_values('lambda').reset_index(drop=True)
erdos_no.to_csv('erdos/erdos_no.csv', index=False)
print(f'\nElapsed: {(time.perf_counter() - start) / 60:.1f} min')
erdos_no


# 
# plt.plot(erdos_infl['k_positive'], erdos_infl['psi_steady_mean'], label='influencers')
# plt.plot(erdos_no['k_positive'], erdos_no['psi_steady_mean'], label='no influencers')
# plt.xlabel('k${^+}$')
# plt.ylabel('polarisation')
# plt.legend()

# ## 7. Empirical Graphs

# <h2>7.1 Last.fm Friendship Network</h2>
# <br>
# The following graph is a network consisting of friendships
# on the music-sharing platform Last.fm:
# <br>
# n = 188,672 <br>
# &lt;k&gt; = 5.49
# <br>
# <a href="https://networks.skewed.de/net/lastfm_friendships">
#     Last.fm Friendship Network Dataset
# </a>

# In[ ]:


with open("empirical_graphs/friends.gml", encoding="utf-8") as f:
    text = f.read().encode("ascii", "ignore").decode("ascii")

text = re.sub(r"^\s*_pos\s.*$\n?", "", text, flags=re.M)   # drop the _pos lines

graph = nx.parse_gml(text, label="id")


# In[ ]:


friends_infl = experiment(graph=graph, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/LastFM.csv')
friends_no = experiment(graph=graph, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/LastFM.csv')


# In[ ]:


infl  = pd.read_csv('empirical_graphs/influencers/LastFM.csv')
no_infl  = pd.read_csv('empirical_graphs/no_influencers/LastFM.csv')

plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('Friendship Network')

plt.legend()


# <h2>7.2 High school temporal contacts — Facebook</h2>
# <br>
# Networks of contacts and friendships among the students of nine classes of a high school (the "classes préparatoires" Lycée Thiers) in Marseilles, France, collected by the SocioPatterns collaboration in December 2013:
# <br>
# n = 329 <br>
# &lt;k&gt; = 8.74
# <br>
# <a href="https://networks.skewed.de/net/sp_high_school">
#     High school temporal contacts
# </a>

# In[ ]:


with open("empirical_graphs/facebook.gml", encoding="utf-8") as f:
    text = f.read()

G = nx.Graph()

# nodes: take the first id and the gender inside each node [ ... ] block
for block in re.finditer(r"\bnode\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    node_id = int(re.search(r"\bid\s+(-?\d+)", body).group(1))
    g = re.search(r"\bgender\s+(-?\d+)", body)
    G.add_node(node_id, gender=int(g.group(1)) if g else None)

# edges: source and target inside each edge [ ... ] block
for block in re.finditer(r"\bedge\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    s = int(re.search(r"\bsource\s+(-?\d+)", body).group(1))
    t = int(re.search(r"\btarget\s+(-?\d+)", body).group(1))
    G.add_edge(s, t)
facebook_infl = experiment(graph=G, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/high_school_facebook.csv')
facebook_no = experiment(graph=G, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/high_school_facebook.csv') 


# In[ ]:


infl = pd.read_csv('empirical_graphs/influencers/high_school_facebook.csv')
no_infl = pd.read_csv('empirical_graphs/no_influencers/high_school_facebook.csv')

plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('High school temporal contacts — Facebook')
plt.legend()


# <h2>7.3 Ugandan Villages</h2>
# <br>
# Friendship networks among the households of 17 rural villages bordering Lake Victoria in Mayuge District, Uganda:
# <br> <br>
# <strong>Ugandan Village 4:</strong> <br>
# n = 320 <br>
# &lt;k&gt; = 14.39 <br> <br>
# <strong>Ugandan Village 10:</strong> <br>
# n = 207 <br>
# &lt;k&gt; = 11.40
# <br> <br>
# <a href="https://networks.skewed.de/net/ugandan_village">
#     Ugandan Villages
# </a>

# In[ ]:


with open("empirical_graphs/friendship-4.gml", encoding="utf-8") as f:
    text = f.read()

G = nx.Graph()

# nodes: take the first id and the gender inside each node [ ... ] block
for block in re.finditer(r"\bnode\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    node_id = int(re.search(r"\bid\s+(-?\d+)", body).group(1))
    g = re.search(r"\bgender\s+(-?\d+)", body)
    G.add_node(node_id, gender=int(g.group(1)) if g else None)

# edges: source and target inside each edge [ ... ] block
for block in re.finditer(r"\bedge\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    s = int(re.search(r"\bsource\s+(-?\d+)", body).group(1))
    t = int(re.search(r"\btarget\s+(-?\d+)", body).group(1))
    G.add_edge(s, t)
ugandan4_infl = experiment(graph=G, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/ugandan_village_4.csv')
ugandan4_no = experiment(graph=G, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/ugandan_village_4.csv') 


# In[ ]:


infl = pd.read_csv('empirical_graphs/influencers/ugandan_villages_4.csv')
no_infl = pd.read_csv('empirical_graphs/no_influencers/ugandan_villages_4.csv')

plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('Ugandan Village 4')
plt.legend()


# In[ ]:


with open("empirical_graphs/friendship-10.gml", encoding="utf-8") as f:
    text = f.read()

G = nx.Graph()

# nodes: take the first id and the gender inside each node [ ... ] block
for block in re.finditer(r"\bnode\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    node_id = int(re.search(r"\bid\s+(-?\d+)", body).group(1))
    g = re.search(r"\bgender\s+(-?\d+)", body)
    G.add_node(node_id, gender=int(g.group(1)) if g else None)

# edges: source and target inside each edge [ ... ] block
for block in re.finditer(r"\bedge\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    s = int(re.search(r"\bsource\s+(-?\d+)", body).group(1))
    t = int(re.search(r"\btarget\s+(-?\d+)", body).group(1))
    G.add_edge(s, t)
ugandan10_infl = experiment(graph=G, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/ugandan_villages_10.csv')
ugandan10_no = experiment(graph=G, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/ugandan_villages_10.csv') 


# In[ ]:


infl = pd.read_csv('empirical_graphs/influencers/ugandan_villages_10.csv')
no_infl = pd.read_csv('empirical_graphs/no_influencers/ugandan_villages_10.csv')

plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('Ugandan Village 10')
plt.legend()


# <h2>7.4 Aarhus Computer Science Department</h2>
# <br>
# A multiplex network of five kinds of relationships among 61 employees of the Department of Computer Science at Aarhus University, Denmark.
# <br> 
# n = 61 <br>
# &lt;k&gt; = 20.33 <br>
# <a href="https://networks.skewed.de/net/cs_department">
#     Aarhus CS Department
# </a>

# In[ ]:


with open("empirical_graphs/aarhus.gml", encoding="utf-8") as f:
    text = f.read()

G = nx.Graph()

# nodes: take the first id and the gender inside each node [ ... ] block
for block in re.finditer(r"\bnode\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    node_id = int(re.search(r"\bid\s+(-?\d+)", body).group(1))
    g = re.search(r"\bgender\s+(-?\d+)", body)
    G.add_node(node_id, gender=int(g.group(1)) if g else None)

# edges: source and target inside each edge [ ... ] block
for block in re.finditer(r"\bedge\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    s = int(re.search(r"\bsource\s+(-?\d+)", body).group(1))
    t = int(re.search(r"\btarget\s+(-?\d+)", body).group(1))
    G.add_edge(s, t)
aarhus_infl = experiment(graph=G, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/aarhus_cs_department.csv')
aarhus_no = experiment(graph=G, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/aarhus_cs_department.csv') 


# In[ ]:


infl = pd.read_csv('empirical_graphs/influencers/aarhus_cs_department.csv')
no_infl = pd.read_csv('empirical_graphs/no_influencers/aarhus_cs_department.csv')


plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('Aarhus CS Department')

plt.legend()


# <h2>7.5 Wikipedia edit wars</h2>
# <br>
# A network representing editorial interactions among editors of the English Wikipedia.
# <br> 
# n = 118,100 <br>
# &lt;k&gt; = 49.41 <br>
# <a href="https://networks.skewed.de/net/wikiconflict">
#     Wikipedia edit wars
# </a>

# In[ ]:


with open("empirical_graphs/wikipedia.gml", encoding="utf-8") as f:
    text = f.read()

G = nx.Graph()

# nodes: take the first id and the gender inside each node [ ... ] block
for block in re.finditer(r"\bnode\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    node_id = int(re.search(r"\bid\s+(-?\d+)", body).group(1))
    g = re.search(r"\bgender\s+(-?\d+)", body)
    G.add_node(node_id, gender=int(g.group(1)) if g else None)

# edges: source and target inside each edge [ ... ] block
for block in re.finditer(r"\bedge\s*\[(.*?)\]", text, re.S):
    body = block.group(1)
    s = int(re.search(r"\bsource\s+(-?\d+)", body).group(1))
    t = int(re.search(r"\btarget\s+(-?\d+)", body).group(1))
    G.add_edge(s, t)
wiki_infl = experiment(graph=G, verbose=True, convergence_criteria=0, csv_path='empirical_graphs/influencers/wiki_edit_wars.csv')
wiki_no = experiment(graph=G, verbose=True, convergence_criteria=0, gamma=0.0, csv_path='empirical_graphs/no_influencers/wiki_edit_wars.csv') 


# In[ ]:


infl = pd.read_csv('empirical_graphs/influencers/wiki_edit_wars.csv')
no_infl = pd.read_csv('empirical_graphs/no_influencers/wiki_edit_wars.csv')

plt.plot(infl['timestep'], infl['polarisation'], label='influencers')
plt.plot(infl['timestep'], no_infl['polarisation'], label='no_influencers')

plt.xlabel('timesteps')
plt.ylabel('polarisation')
plt.title('Wikipedia Edit Wars')
plt.legend()


# In[ ]:


friends = pd.read_csv('empirical_graphs/influencers/friends.csv')['polarisation']
facebook = pd.read_csv('empirical_graphs/influencers/facebook.csv')['polarisation']
ugandan_4 = pd.read_csv('empirical_graphs/influencers/ugandan_4.csv')['polarisation']
ugandan_10 = pd.read_csv('empirical_graphs/influencers/ugandan_10.csv')['polarisation']
aarhus = pd.read_csv('empirical_graphs/influencers/aarhus.csv')['polarisation']
wiki = pd.read_csv('empirical_graphs/influencers/wiki.csv')['polarisation']

t = range(0, 2001)
plt.figure(figsize=(10, 5))
plt.title('Different Networks with Influencers')

plt.plot(t, friends, label='LastFM')
plt.plot(t, facebook, label='High School Facebook')
plt.plot(t, ugandan_4, label='Uganandan Village 4')
plt.plot(t, ugandan_10, label='Ugandan Village 10')
plt.plot(t, aarhus, label='Aarhus CS Department')
plt.plot(t, wiki, label='Wikipedia Edit Wars')

plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
plt.tight_layout()
plt.show()


# In[ ]:


friends = pd.read_csv('empirical_graphs/no_influencers/friends.csv')['polarisation']
facebook = pd.read_csv('empirical_graphs/no_influencers/facebook.csv')['polarisation']
ugandan_4 = pd.read_csv('empirical_graphs/no_influencers/ugandan_4.csv')['polarisation']
ugandan_10 = pd.read_csv('empirical_graphs/no_influencers/ugandan_10.csv')['polarisation']
aarhus = pd.read_csv('empirical_graphs/no_influencers/aarhus.csv')['polarisation']
wiki = pd.read_csv('empirical_graphs/no_influencers/wiki.csv')['polarisation']

plt.figure(figsize=(10, 5))
plt.title('Different Networks without Influencers')
plt.plot(t, friends, label='LastFM')
plt.plot(t, facebook, label='High School Facebook')
plt.plot(t, ugandan_4, label='Uganandan Village 4')
plt.plot(t, ugandan_10, label='Ugandan Village 10')
plt.plot(t, aarhus, label='Aarhus CS Department')
plt.plot(t, wiki, label='Wikipedia Edit Wars')

plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
plt.tight_layout()
plt.show()


# In[ ]:




