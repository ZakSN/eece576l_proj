import argparse
import os
import sys
import re
import subprocess
import concurrent.futures
import contextlib
import io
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

xcvupDeviceData.__init__ = new_xcvup_init

# wa should pick up the hacked device data now
import wa
sys.path.remove(wadir)

class Job:
    def __init__(self, classpath, capture_output):
        self.classpath = classpath
        self.capture_output = capture_output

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
            names = ['zipcpu', 'vortex', 'jt12', 'cva5', 'regex_coprocessor']
            dn = os.path.dirname(path)
            bn = os.path.basename(path)
            vector = re.search(r'_\d{1,3}_0', dn).group()
            vector = vector.split('_')[1]
            version = re.search(r'\d{1,3}', bn).group()
            name = None
            for n in names:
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

class WriteWaGraph(Job):
    def operation(self, physical_netlist):
        '''
        write the timing graph out of the wa
        '''
        physical_netlist = os.path.abspath(physical_netlist)
        if self.capture_output:
            with io.StringIO() as output:
                with contextlib.redirect_stdout(output):
                    analyzer = wa.WirelengthAnalyzer(physical_netlist, 1)
                    analyzer.find_critical_wirelength()
        else:
            analyzer = wa.WirelengthAnalyzer(physical_netlist, 1)
            analyzer.find_critical_wirelength()

        print(len(analyzer.G.nodes))
        print(len(analyzer.G.edges))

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

        # extract node features (where available):
        node_features = np.empty((len(nodelist), 2), dtype='int16')
        for n in nodelist:
            sl = analyzer.phys.strList
            seg = analyzer.G.nodes[n]['segment']
            w = seg.which()
            s = ''
            if w == 'belPin':
                s = sl[seg.belPin.site]
            elif w == 'sitePin':
                s = sl[seg.sitePin.site]
            elif w == 'pip':
                s = sl[seg.pip.tile]
            elif w == 'sitePIP':
                s = sl[seg.sitePIP.site]
            matches = re.findall(r'\d+', s)
            numbers = list(map(int, matches))
            node_features[n][0] = numbers[0]
            node_features[n][1] = numbers[1]

        graph_path = physical_netlist.split('.')[0] + '.npz'
        np.savez_compressed(graph_path,
            adj_data=adj_mat.data,
            adj_indices=adj_mat.indices,
            adj_indptr=adj_mat.indptr,
            adj_shape=np.array(adj_mat.shape),
            node_features=node_features)
        return graph_path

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
            datapoint = future_to_datapoint[future]
            completed.append(future.result())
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
    jobs = [DCPToFPGAIF.__name__, CollectWAErrors.__name__, WriteWaGraph.__name__]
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

    completions = run_jobs(args.j, job.operation, args.datapaths)
    job.report_results(completions)

if __name__ == "__main__":
    main()
