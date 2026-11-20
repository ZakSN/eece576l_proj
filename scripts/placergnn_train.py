import os
import sys
import torch
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')
classicaldir = os.path.join(parent_directory, 'classical')

sys.path.insert(0, mldir)
#from models import PlacerGNN
sys.path.remove(mldir)

sys.path.insert(0, classicaldir)
from annealer import simulated_annealing
sys.path.remove(classicaldir)

import tgraph
import build_train_test_sets

from placergnn_dataprep import convert_to_dataset
from routergnn_train import report_stats

def test_model(model, loader, name=""):
    with torch.no_grad():
        for batch in loader:
            pred = model(x=batch.x,
                         edge_index=batch.edge_index,
                        )

    print(name,"Accuracy:")
    report_stats(pred.squeeze()[batch.node_index], batch.y[batch.node_index], verbose=True)


def main():
    graphs = tgraph.main(print_histo=False)
    print()
    train, validate, test = build_train_test_sets.main(graphs,
                                                       convert_to_dataset,
                                                      )
    print()

    model = None

    test_model(simulated_annealing, test, "Annealer Test")

if __name__ == "__main__":
    main()
