import argparse
import os
import re
import subprocess
import concurrent.futures

class jobs:
    @staticmethod
    def dcp_to_fpgaif(classpath, datapoint):
        '''
        1. make dir with unique data_point name
        2. run DcpToInterchange in data_point directory
        3. mv *.netlist, *.phys *.xdc to ../<unique_data_point_name>.<extension>
        4. remove tmp dir
        '''
        os.mkdir(datapoint['name'])
        cmd = [
            'java',
            '-cp', classpath,
            'com.xilinx.rapidwright.interchange.DcpToInterchange',
            datapoint['path']
        ]
        cwd = os.getcwd()
        cwd = os.path.join(cwd, datapoint['name'])

        subprocess.run(cmd, cwd=cwd, capture_output=True)

        oldname = os.path.basename(datapoint['path']).split('.')[0]
        for out in ['.netlist', '.phys', '.xdc']:
            os.rename(os.path.join(cwd, oldname + out),
                os.path.join(os.getcwd(), datapoint['name']+out))

        os.rmdir(cwd)

def path_to_name(path):
    '''
    The source dataset has substantial directory hierarchy we need to flatten
    '''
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

def run_jobs(j, classpath, dataset):
    completed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=j) as executor:
        future_to_datapoint = {executor.submit(jobs.dcp_to_fpgaif, classpath, datapoint):
                    datapoint for datapoint in dataset}
        for future in concurrent.futures.as_completed(future_to_datapoint):
            datapoint = future_to_datapoint[future]
            completed.append(datapoint)
            print(str(len(completed))+"/"+str(len(dataset))+
                  " ("+str(int(len(completed)/len(dataset)*100))+"%)",
                  end='\r', flush=True)

def main():
    parser = argparse.ArgumentParser(
        prog = 'parallel_dataset_op',
        description = 'Take a list of file paths and run an operation'
    )
    parser.add_argument('data_in', type=str, nargs='+', help='Path to operate over')
    parser.add_argument('-j', default=20, type=int, help='Parallelization factor')
    args = parser.parse_args()

    dataset = [path_to_name(os.path.abspath(x)) for x in args.data_in]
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

    #print(classpath)
    #print(dataset[0])
    #jobs.dcp_to_fpgaif(classpath, dataset[0])

    run_jobs(args.j, classpath, dataset)

if __name__ == "__main__":
    main()
