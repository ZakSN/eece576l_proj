import torch
import torch_geometric
from torch_geometric.loader import DataLoader

def convert_to_dataset(datalist, batch_size, shuffle, **kwargs):
    dataset = []
    for datapoint_idx, datapoint in enumerate(datalist):
        completion = str(int((datapoint_idx/len(datalist))*100))+'%'
        print(completion,"Converting",datapoint.graph,"to datapoint", end='\r', flush=True)

        x = datapoint.x.clone()
        x[datapoint.u_nodes,:] = torch.tensor([-1,-1,-1],dtype=torch.float)
        edge_index = datapoint.edge_index
        u_nodes = datapoint.u_nodes
        y = datapoint.x[:,:2]

        d = torch_geometric.data.Data(
            x=x,
            edge_attr=None,
            edge_index=edge_index,
            node_index=u_nodes,
            y=y
        )
        dataset.append(d)
    print()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
