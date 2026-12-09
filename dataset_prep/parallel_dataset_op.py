import argparse
import hashlib
import os
import sys
import re
import subprocess
import concurrent.futures
import contextlib
import io
import gzip
import networkx as nx
from scipy.sparse import csr_array
from scipy.sparse import save_npz, load_npz
import numpy as np

# adjust python path to import dependencies from the routing contest
current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
wadir = os.path.join(parent_directory, 'fpga24_routing_contest', 'wirelength_analyzer')
sys.path.insert(0, wadir)

# My benchmarks are implemented in timing driven mode and therefore impinge on
# routing resources that the contest benchmarks do not. In particular some of
# my benchmarks have signals routed throught RCLK_INT_L tiles. Rather than fork
# or copy wa.py we insert the relevant architectural details (i.e. tile_type)
# here. Disgusting hack curtesy of 32B Qwen2.5-coder
from xcvup_device_data import xcvupDeviceData
original_xcvup_init = xcvupDeviceData.__init__

def new_xcvup_init(self, *args, **kwargs):
    original_xcvup_init(self, *args, **kwargs)
    self.tile_types.add('RCLK_INT_L')
    self.tile_types.add('RCLK_CLEM_L')
    self.tile_types.add('RCLK_BRAM_INTF_L')
    self.tile_types.add('RCLK_DSP_INTF_L')
    self.tile_types.add('RCLK_BRAM_INTF_TD_L')
    self.tile_types.add('RCLK_RCLK_URAM_INTF_L_FT')

    self.cells['RAMS64E1'] = self.ram_64e

xcvupDeviceData.__init__ = new_xcvup_init

# wa should pick up the hacked device data now
import wa
sys.path.remove(wadir)

# adjust python path to import routing contest dependencies
fpgaifdir = os.path.join(parent_directory,'fpga_routing_contest',
                          'fpga-interchange-schema','interchange')
sys.path.insert(0,fpgaifdir)
import PhysicalNetlist_capnp
import LogicalNetlist_capnp
sys.path.remove(fpgaifdir)

class Job:
    def __init__(self, classpath, capture_output):
        self.classpath = classpath
        self.capture_output = capture_output
        self.names = ['zipcpu', 'vortex', 'jt12', 'cva5', 'regex_coprocessor']

    def operation(self):
        raise NotImplementedError

    def report_results(self):
        raise NotImplementedError

class DCPToFPGAIF(Job):
    def operation(self, datapath):
        '''
        1. make dir with unique data_point name
        2. run DcpToInterchange in data_point directory
        3. mv *.netlist, *.phys *.xdc to ../<unique_data_point_name>.<extension>
        4. remove tmp dir
        '''
        def path_to_name(path):
            '''
            The source dataset has substantial directory hierarchy we need to flatten
            '''
            path = os.path.abspath(path)
            dn = os.path.dirname(path)
            bn = os.path.basename(path)
            vector = re.search(r'_\d{1,3}_0', dn).group()
            vector = vector.split('_')[1]
            version = re.search(r'\d{1,3}', bn).group()
            name = None
            for n in self.names:
                if n in path:
                    name = n
            partial = ''
            if 'partial' in bn:
                partial = '_unlabelled'
            return {
                    'name': name+partial+'_'+vector+'_'+version,
                    'vec': int(vector),
                    'ver': int(version),
                    'bname': name,
                    'path':path
                }

        datapoint = path_to_name(datapath)

        os.mkdir(datapoint['name'])
        cmd = [
            'java',
            '-cp', self.classpath,
            'com.xilinx.rapidwright.interchange.DcpToInterchange',
            datapoint['path']
        ]
        cwd = os.getcwd()
        cwd = os.path.join(cwd, datapoint['name'])

        subprocess.run(cmd, cwd=cwd, capture_output=self.capture_output)

        oldname = os.path.basename(datapoint['path']).split('.')[0]
        for out in ['.netlist', '.phys', '.xdc']:
            os.rename(os.path.join(cwd, oldname + out),
                os.path.join(os.getcwd(), datapoint['name']+out))

        os.rmdir(cwd)
        return datapoint

    def report_results(self, results):
        print("Completed Jobs:")
        for r in results:
            print(r['name'])

class CollectWAErrors(Job):
    def operation(self, physical_netlist):
        '''
        run the wirelength analyzer on the provided physical netlist and return
        '''
        physical_netlist = os.path.abspath(physical_netlist)
        try:
            with io.StringIO() as output:
                with contextlib.redirect_stdout(output):
                    analyzer = wa.WirelengthAnalyzer(physical_netlist, 1)
        except Exception as e:
            return (physical_netlist, str(e))

    def report_results(self, results):
        print("Physical Netlist Errors:")
        for r in results:
            try:
                print(r[0])
                print('\t'+r[1])
            except TypeError:
                pass

class WriteWAGraph(Job):
    def operation(self, physical_netlist):
        '''
        write the timing graph out of the wa
        '''
        physical_netlist = os.path.abspath(physical_netlist)

        def run_wa():
            analyzer = wa.WirelengthAnalyzer(physical_netlist, 1)
            #analyzer.find_critical_wirelength()
            analyzer.join_nets()
            cycles = list(nx.simple_cycles(analyzer.G))
            if len(cycles) != 0:
                print("WARNING: breaking",len(cycles),"cycle(s) in",physical_netlist)
                for cycle in cycles:
                    try:
                        analyzer.G.remove_edge(cycle[0], cycle[1])
                    except nx.exception.NetworkXError:
                        pass
                assert nx.is_directed_acyclic_graph(analyzer.G)
            return analyzer

        if self.capture_output:
            with io.StringIO() as output:
                with contextlib.redirect_stdout(output):
                    analyzer = run_wa()
        else:
            analyzer = run_wa()

        if not self.capture_output:
            print('labelled nodes:',len(analyzer.G.nodes))
            print('labelled edges:',len(analyzer.G.edges))

        # manually build a sparse adjacency matrix
        # unfortunately can't use builtin networkx functions, since they don't
        # like the custom classes used in wa.py
        wl = []
        src = []
        snk = []
        nodelist = sorted(analyzer.G.nodes)
        node_to_idx = {n: i for i, n in enumerate(nodelist)}
        for n in nodelist:
            for m in analyzer.G.neighbors(n):
                wl.append(analyzer.G[n][m]['wirelength'])
                src.append(node_to_idx[n])
                snk.append(node_to_idx[m])

        N = len(nodelist)
        adj_mat = csr_array((wl, (src, snk)), shape=(N,N))

        def site_type_hash(site_string):
            """Hash the site-type prefix (e.g. 'SLICE', 'RAMB36', 'DSP48E2')
            to a stable int16-range integer using MD5."""
            m = re.match(r'^(.+?)_X\d+Y\d+', site_string)
            prefix = m.group(1) if m else site_string
            return int(hashlib.md5(prefix.encode()).hexdigest()[:4], 16) % 32767

        # extract node features (where available):
        # All Xilinx site/tile names follow <TYPE>_X<col>Y<row>; anchoring to
        # the _X...Y... suffix avoids misreading numbers embedded in type names
        # (e.g. RAMB36, URAM288, DSP48E2, GTYE4).
        # Column 2 is a deterministic hash of the site-type prefix, giving the
        # model a signal to distinguish SLICE / RAMB / URAM / DSP / IO etc.
        node_features = np.empty((len(nodelist), 3), dtype='int16')
        sl = analyzer.phys.strList
        for n in nodelist:
            seg = analyzer.G.nodes[n]['segment']
            w = seg.which()
            if w == 'belPin':
                s = sl[seg.belPin.site]
            elif w == 'sitePin':
                s = sl[seg.sitePin.site]
            elif w == 'pip':
                s = sl[seg.pip.tile]
            elif w == 'sitePIP':
                s = sl[seg.sitePIP.site]
            else:
                s = ''
            m = re.search(r'_X(\d+)Y(\d+)', s)
            if m:
                node_features[n][0] = int(m.group(1))
                node_features[n][1] = int(m.group(2))
            else:
                node_features[n][0] = 0
                node_features[n][1] = 0
                print(f"WARNING: could not parse coordinates from: {s!r}")
            node_features[n][2] = site_type_hash(s)

        graph_path = physical_netlist.split('.')[0] + '.npz'

        # discover unlabelled edges:
        u_edges, u_nodes = self.discover_unlabelled_edges(physical_netlist,
                                                 analyzer.phys, analyzer.G)
        if not self.capture_output:
            print("Unlabelled T-graph edges:", len(u_edges))

        np.savez_compressed(graph_path,
            adj_data=adj_mat.data,
            adj_indices=adj_mat.indices,
            adj_indptr=adj_mat.indptr,
            adj_shape=np.array(adj_mat.shape),
            node_features=node_features,   # shape (N, 2): site X, site Y
            u_edges=u_edges,
            u_nodes=u_nodes)

        return graph_path

    def read_capnp(self, netlist_path):
        with open(netlist_path, 'rb') as f:
            magic = f.read(2)
            f.seek(0)
            if magic == b'\x1f\x8b':
                f = gzip.GzipFile(fileobj=f)
            with PhysicalNetlist_capnp.PhysNetlist.from_bytes(f.read(), traversal_limit_in_words=sys.maxsize, nesting_limit=2**20) as netlist:
                nl = netlist
        return nl

    def is_routed(self, route_branch):
        """
        Args:
            route_branch: the source FPGA Interchange Formate RouteBranch

        Raises:
            ValueError: if a leaf segment that is not a sitePin or belPin is
            discovered
        """
        stack = [b for b in route_branch.branches]
        while len(stack) != 0:
            branch = stack.pop()
            route_branch = branch
            seg = route_branch.routeSegment
            if len(route_branch.branches) == 0:
                if seg.which() == 'sitePin':
                    pass
                elif seg.which() != 'belPin':
                    return False
                else:
                    return True
            else:
                for b in route_branch.branches:
                    stack.append(b)

    def find_unrouted_nets(self, phys):
        """
        Raises:
            AssertionError: if an unknown net type is found
            AssertionError: if a net with a non belPin source is found
        """
        sl = phys.strList
        nets_with_stubs = 0
        stub_count = 0
        nets_with_multiple_sources = 0
        multisource_count = 0
        unrouted_physnets = []
        global_drivers = xcvupDeviceData().global_net_drivers
        for n in phys.physNets:
            this_net = sl[n.name]
            if n.type != "signal":
                assert n.type in ('gnd', 'vcc')
                continue
            if this_net == 'GLOBAL_USEDNET':
                continue
            if len(n.stubs) != 0:
                if len(n.sources) == 0:
                    # Nets with stubs but no sources are assumed to be hierarchical ports
                    continue
                nets_with_stubs += 1
                stub_count += len(n.stubs)
            if len(n.sources) > 1:
                nets_with_multiple_sources += 1
                multisource_count += len(n.sources)
            for branch in n.sources:
                w = branch.routeSegment.which()
                assert w == 'belPin', "Found root edge of type "+w+" on net "+this_net
                # Omit source (BELPins) that don't have any fanout
                if len(branch.branches) == 0:
                    continue
                if sl[branch.routeSegment.belPin.bel] in global_drivers:
                    pass
                else:
                    if not self.is_routed(branch):
                        unrouted_physnets.append(n)
        if nets_with_stubs != 0:
            pass
            #print("stubs:",nets_with_stubs) # probably io in ooc
            #warnings.warn("Found "+str(stub_count)+" stubs across "+str(nets_with_stubs)+" nets")
        if nets_with_multiple_sources != 0:
            pass
            #print("multisrc:",nets_with_multiple_sources)
            #warnings.warn("Found "+str(multisource_count)+" sources across "+str(nets_with_multiple_sources)+" nets")
        return unrouted_physnets

    def discover_unlabelled_edges(self, physical_netlist_path, phys, G):
        unlabelled = os.path.basename(physical_netlist_path)
        for n in self.names:
            if n in unlabelled:
                unlabelled = unlabelled.replace(n, n+'_unlabelled')
                if not self.capture_output:
                    print("Looking for unrouted nets in:",unlabelled)
                break
        unlabelled = os.path.join(os.path.dirname(physical_netlist_path), unlabelled)
        try:
            unlabelled_phys = self.read_capnp(unlabelled)
        except FileNotFoundError:
            return np.empty((0,2), dtype=np.int32), np.empty(0, dtype=np.int32)

        unrouted_physnets = self.find_unrouted_nets(unlabelled_phys)

        if not self.capture_output:
            print("labelled nets:", len(phys.physNets))
            print("unrouted nets:", len(unrouted_physnets))

        unlabelled_sl = unlabelled_phys.strList
        labelled_sl = phys.strList

        unlabelled_srcs = []
        for u in unrouted_physnets:
            for src in u.sources:
                s = unlabelled_sl[src.routeSegment.belPin.site]
                b = unlabelled_sl[src.routeSegment.belPin.bel]
                p = unlabelled_sl[src.routeSegment.belPin.pin]
                usrc = (s,b,p)
                if not self.capture_output:
                    print("Unrouted src:", ' '.join((s,b,p)))
                unlabelled_srcs.append(usrc)

        # have names of unlabelled sources
        # must iterate through timing graph checking each node to see if its name
        # matches an unlabelled source
        u_nodes = []
        for usrc in unlabelled_srcs:
            for n_idx in G.nodes:
                segment = G.nodes[n_idx]['segment']
                w = segment.which()
                if w != 'belPin':
                    continue
                if (labelled_sl[segment.belPin.site] == usrc[0] and
                    labelled_sl[segment.belPin.bel] == usrc[1] and
                    labelled_sl[segment.belPin.pin] == usrc[2]):
                    u_nodes.append(n_idx)
                else:
                    continue

        u_edges_list = [edge for n in u_nodes for edge in G.edges(n)]
        u_edges = np.array(u_edges_list, dtype=np.int32).reshape(-1, 2)
        u_nodes = np.array(u_nodes, dtype=np.int32)
        return u_edges, u_nodes

    def report_results(self, results):
        print("Timing graphs written:")
        for r in results:
            print(r)

def run_jobs(j, job, dataset):
    completed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=j) as executor:
        future_to_datapoint = {executor.submit(job, datapoint):
                    datapoint for datapoint in dataset}
        for future in concurrent.futures.as_completed(future_to_datapoint):
            try:
                datapoint = future_to_datapoint[future]
                completed.append(future.result())
            except Exception as e:
                print(f"Job failed for datapoint {datapoint}")
                raise e
            print(str(len(completed))+"/"+str(len(dataset))+
                  " ("+str(int(len(completed)/len(dataset)*100))+"%)",
                  end='\r', flush=True)
    return completed

def main():
    parser = argparse.ArgumentParser(
        prog = 'parallel_dataset_op',
        description = 'Take a list of file paths and run an operation'
    )
    parser.add_argument('datapaths', type=str, nargs='+', help='Paths to operate over')
    parser.add_argument('-j', default=20, type=int, help='Parallelization factor')
    parser.add_argument('--verbose', action='store_false', default=True, help='Print subprocess output')
    jobs = [DCPToFPGAIF.__name__, CollectWAErrors.__name__, WriteWAGraph.__name__]
    parser.add_argument('--job_type', default=jobs[0], choices=jobs)
    args = parser.parse_args()

    classpath = None

    try:
        jcp = os.environ['CLASSPATH']
    except KeyError:
        # likely: CLASSPATH=../fpga24_routing_contest/RapidWright/bin/:../fpga24_routing_contest/RapidWright/jars/*
        print("Missing Java Class Path")
        return
    else:
        paths = jcp.split(':')
        paths = [os.path.abspath(p) for p in paths]
        classpath = ':'.join(paths)

    job_type = getattr(sys.modules[__name__], args.job_type)
    job = job_type(classpath, args.verbose)

    if args.j > 1:
        completions = run_jobs(args.j, job.operation, args.datapaths)
        job.report_results(completions)
    else:
        # single thread mode for debug
        completions = []
        for d in args.datapaths:
            completions.append(job.operation(d))
        job.report_results(completions)

if __name__ == "__main__":
    main()
