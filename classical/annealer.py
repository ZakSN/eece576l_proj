import torch
import random
import math

'''
Basic Simulated Annealer writen with Qwen

Takes a tensor of node features and an edge_list as input. Identifies all
nodes with features set to the dummy value (-1,-1) and runs simulated annealing
over them such that all unknown nodes are assigned a real placement that does
not collide with any fixed nodes or other dummy nodes
'''

def compute_hpwl(x, edge_list):
    src = edge_list[0]
    trg = edge_list[1]
    src_pos = x[src]
    trg_pos = x[trg]
    delta = torch.abs(src_pos - trg_pos)
    return delta.sum(dim=1).sum().item()

def get_free_node_indices(x):
    return [i for i in range(len(x)) if x[i][0] == -1 and x[i][1] == -1]

def initialize_free_nodes(x, max_x, max_y, free_indices):
    occupied = set()
    # Add fixed positions to occupied set
    for i in range(len(x)):
        if x[i][0] != -1 or x[i][1] != -1:
            occupied.add((x[i][0].item(), x[i][1].item()))
    
    # Initialize free nodes randomly without overlap
    for idx in free_indices:
        attempts = 0
        while attempts < 1000:
            px = random.randint(1, max_x)
            py = random.randint(1, max_y)
            pos = (px, py)
            if pos not in occupied:
                x[idx][0] = px
                x[idx][1] = py
                occupied.add(pos)
                break
            attempts += 1
        if attempts == 1000:
            raise RuntimeError("Failed to initialize free nodes without overlap")
    return x

def propose_move(x, free_indices, max_x, max_y, occupied):
    # Pick a random free node to move
    idx = random.choice(free_indices)
    current_pos = (x[idx][0].item(), x[idx][1].item())
    
    # Create a temporary occupied set that excludes the current position of the node being moved
    temp_occupied = occupied - {current_pos}
    
    # Find all available positions by sampling more aggressively
    available_positions = []
    max_samples = 10000
    sample_count = 0
    while sample_count < max_samples:
        px = random.randint(1, max_x)
        py = random.randint(1, max_y)
        new_pos = (px, py)
        if new_pos not in temp_occupied:
            available_positions.append(new_pos)
        sample_count += 1
    
    if not available_positions:
        # Fall back to systematic search
        for px in range(1, max_x + 1):
            for py in range(1, max_y + 1):
                new_pos = (px, py)
                if new_pos not in temp_occupied:
                    available_positions.append(new_pos)
                    if len(available_positions) > 100:
                        break
            if len(available_positions) > 100:
                break
    
    if not available_positions:
        return None, None, None
    
    # Pick a random available position
    new_pos = random.choice(available_positions)
    
    # Temporarily remove current position from occupied, add new position
    new_occupied = occupied - {current_pos} | {new_pos}
    return idx, new_pos, new_occupied

def simulated_annealing(x, edge_index, max_x=107, max_y=199, 
                        initial_temp=100.0, cooling_rate=0.995, 
                        max_iterations=10000, verbose=False):
    x = x[:,:2] # ignore type_codes
    edge_list = edge_index
    # Diagnostic checks
    if verbose:
        print("=== Input Data Diagnostics ===")
        print(f"x shape: {x.shape}")
        print(f"edge_list shape: {edge_list.shape}")
        print(f"max_x: {max_x}, max_y: {max_y}")
        
        # Check for free nodes
        free_indices_before = get_free_node_indices(x)
        print(f"Number of free nodes: {len(free_indices_before)}")
        print(f"Number of fixed nodes: {len(x) - len(free_indices_before)}")
        
        # Check if any free nodes exist
        if len(free_indices_before) == 0:
            print("WARNING: No free nodes found! All nodes are fixed.")
        
        # Check for (-1, -1) pattern
        neg_ones = [(i, x[i].tolist()) for i in range(len(x)) if x[i][0] == -1 and x[i][1] == -1]
        print(f"Nodes with (-1, -1): {len(neg_ones)}")
        
        # Check data type
        print(f"x dtype: {x.dtype}")
        print(f"edge_list dtype: {edge_list.dtype}")
        print("================================")
    
    # Convert x to float for manipulation, then to int positions
    x = x.clone().detach()
    
    # Get free indices BEFORE initializing them (this is critical!)
    free_indices = get_free_node_indices(x)
    
    # Initialize free nodes
    x = initialize_free_nodes(x, max_x, max_y, free_indices)
    
    # Compute initial HPWL
    current_hpwl = compute_hpwl(x, edge_list)
    best_hpwl = current_hpwl
    best_x = x.clone()
    
    if verbose:
        print(f"Iteration 0: HPWL = {current_hpwl}")
    
    # Track occupied positions for constraint checking
    occupied = set()
    for i in range(len(x)):
        if x[i][0] != -1 or x[i][1] != -1:
            occupied.add((x[i][0].item(), x[i][1].item()))
    
    temp = initial_temp
    
    for iteration in range(1, max_iterations + 1):
        # If no free nodes, skip move proposal
        if not free_indices:
            temp *= cooling_rate
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: No free nodes, skipping")
            continue
        
        # Propose a move
        idx, new_pos, new_occupied = propose_move(x, free_indices, max_x, max_y, occupied)
        
        if idx is None:
            # No valid move found, continue
            temp *= cooling_rate
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: HPWL = {current_hpwl} (no move proposed)")
            continue
        
        # Calculate new HPWL
        old_x, old_y = x[idx][0].item(), x[idx][1].item()
        x[idx][0], x[idx][1] = new_pos[0], new_pos[1]
        new_hpwl = compute_hpwl(x, edge_list)
        
        # Acceptance probability
        delta = new_hpwl - current_hpwl
        if delta < 0 or random.random() < math.exp(-delta / temp):
            # Accept move
            current_hpwl = new_hpwl
            occupied = new_occupied
            if new_hpwl < best_hpwl:
                best_hpwl = new_hpwl
                best_x = x.clone()
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: HPWL = {current_hpwl} (accepted move)")
        else:
            # Reject move
            x[idx][0], x[idx][1] = old_x, old_y
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: HPWL = {current_hpwl} (rejected move)")
        
        # Cool down
        temp *= cooling_rate
        
        # Early stopping if temperature is too low
        if temp < 1e-5:
            if verbose:
                print(f"Temperature too low, stopping at iteration {iteration}")
            break
    
    # Final validation: ensure fixed nodes unchanged
    for i in range(len(x)):
        if x[i][0] == -1 and x[i][1] == -1:
            continue  # free node, OK
        if x[i][0] != best_x[i][0] or x[i][1] != best_x[i][1]:
            raise AssertionError("Fixed node was modified during optimization")
    
    return best_x

# Example usage (uncomment to test):
# if __name__ == "__main__":
#     N, E = 5, 3
#     max_x, max_y = 10, 10
#     x = torch.tensor([[-1, -1], [3, 4], [-1, -1], [7, 8], [-1, -1]], dtype=torch.float32)
#     edge_list = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
#     result = simulated_annealing(x, edge_list, max_x, max_y, verbose=True)
#     print(result)
