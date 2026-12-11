import sys
import argparse
import os
import numpy as np
from scipy.sparse import csr_array

def compute_stats(graph):
    with np.load(graph) as f:
        adj = csr_array(
            (f["adj_data"], f["adj_indices"], f["adj_indptr"]),
            shape=tuple(f["adj_shape"]),
        )
        node_features = f["node_features"]
        u_edges = f["u_edges"]
        u_nodes = f["u_nodes"]

    nodes = adj.shape[0]
    edges = adj.nnz

    wl = adj.data
    min_wl = np.min(wl)
    max_wl = np.max(wl)
    med_wl = np.median(wl[wl != 0])

    out_degrees = np.diff(adj.indptr)
    fanout = np.mean(out_degrees)

    return (nodes,
            edges,
            u_edges.shape[0],
            u_nodes.shape[0],
            int(min_wl),
            int(max_wl),
            float(med_wl),
            int(np.count_nonzero(wl)),
            float(fanout))

def compute_mean_stats(dataset):
    s = []

    benchmarks = {}
    for k, v in dataset.items():
        benchmark = k.split('_')[0]
        benchmarks.setdefault(benchmark, list()).append(v)

    g_count = 0
    g_total = None
    for k, v in benchmarks.items():
        count = len(v)
        total = tuple(sum(x) for x in zip(*v))

        g_count += count
        if g_total is None:
            g_total = total
        else:
            g_total = tuple(g + t for g, t in zip(g_total, total))
        avg = tuple(x/count for x in total)
        s.append((k, count, *avg))
    g_avg = tuple(x/g_count for x in g_total)
    s.append(('All', g_count, *g_avg))
    s.append(('Total', g_count, *g_total))
    return s

def print_formatted_tuples(data):
    if not data:
        print("The list is empty.")
        return

    # Extract the header
    header = data[0]
    data = data[1:]

    # Determine the maximum width for each column
    max_str_width = max(len(header[0]), max(len(e[0]) for e in data))
    max_int_width = max(len(header[1]), max(len(str(e[1])) for e in data))
    max_float_widths = [max(len(header[i]), max(len(f"{e[i]:.2f}") for e in data)) for i in range(2, len(header))]

    # Print the header
    header_parts = [
        header[0].ljust(max_str_width),
        header[1].rjust(max_int_width),
        *(header[i].rjust(max_float_widths[i - 2]) for i in range(2, len(header)))
    ]
    print(' '.join(header_parts))

    # Print the formatted tuples
    for e in data:
        str_part = e[0].ljust(max_str_width)
        int_part = str(e[1]).rjust(max_int_width)
        float_parts = [f"{e[i]:.2f}".rjust(max_float_widths[i - 2]) for i in range(2, len(e))]
        print(f"{str_part} {int_part} {' '.join(float_parts)}")

def main():
    parser = argparse.ArgumentParser(description="Read entire dataset's worth of npz files, and report some statistics (does not build graph in memory)")
    parser.add_argument("graph_files", type=str, nargs='+', help="Path to the graph NPZ files")
    args = parser.parse_args()

    dataset_stats = {}

    for idx, gf in enumerate(args.graph_files):
        k = os.path.basename(gf)
        try:
            v = compute_stats(os.path.abspath(gf))
            dataset_stats[k] = v
        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            print("WARN: bad graph?",k)
        print(str(int((idx/len(args.graph_files))*100))+'% '+k, end='\r', flush=True)

    #for k, v in dataset_stats.items():
    #    print(k, v)
    s = compute_mean_stats(dataset_stats)
    s = [("Name", "count", "nodes", "edges", "u edges", "u nodes", "min wl", "max wl", "med wl", "nz wl", "fanout")] + s
    print_formatted_tuples(s)

if __name__ == '__main__':
    main()
