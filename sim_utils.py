import os
import json
import numpy as np
from datetime import datetime


def save_many_run_data(all_best_genomes, all_best_fits, all_avg_fits, all_best_histories,
                       all_final_populations, generations, popsize, demesize, recomb_prob, mutate_prob,
                       units_per_layer, duration, output_dir='data',
                       controller_type='feedforward', ctrnn_size=None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    best_run_idx = np.argmax(all_best_fits)
    overall_best_genome = all_best_genomes[best_run_idx]
    overall_best_fitness = all_best_fits[best_run_idx]

    genome_filename = f"{output_dir}/best_genome_{timestamp}.npy"
    np.save(genome_filename, overall_best_genome)

    all_genomes_filename = f"{output_dir}/all_best_genomes_{timestamp}.npy"
    np.save(all_genomes_filename, np.array(all_best_genomes, dtype=object))

    all_best_fits_filename = f"{output_dir}/all_best_fitness_{timestamp}.npy"
    np.save(all_best_fits_filename, np.array(all_best_fits))

    all_best_histories_filename = f"{output_dir}/all_best_histories_{timestamp}.npy"
    np.save(all_best_histories_filename, np.array(all_best_histories, dtype=object))

    all_avg_fits_filename = f"{output_dir}/all_avg_fitness_{timestamp}.npy"
    np.save(all_avg_fits_filename, np.array(all_avg_fits, dtype=object))

    mean_best_fitness = np.mean(all_best_fits)
    std_best_fitness = np.std(all_best_fits)
    median_best_fitness = np.median(all_best_fits)

    metadata = {
        'timestamp': timestamp,
        'controller_type': controller_type,
        'num_runs': len(all_best_fits),
        'generations': generations,
        'popsize': popsize,
        'demesize': demesize,
        'recomb_prob': recomb_prob,
        'mutate_prob': mutate_prob,
        'units_per_layer': units_per_layer,
        'duration': duration,
        'total_evaluations_per_run': generations * popsize,
        'overall_best_fitness': float(overall_best_fitness),
        'best_run_index': int(best_run_idx),
        'mean_best_fitness': float(mean_best_fitness),
        'std_best_fitness': float(std_best_fitness),
        'median_best_fitness': float(median_best_fitness),
        'genome_size': len(overall_best_genome),
        'files': {
            'best_genome': genome_filename,
            'all_best_genomes': all_genomes_filename,
            'all_best_fitness': all_best_fits_filename,
            'all_best_histories': all_best_histories_filename,
            'all_avg_fitness': all_avg_fits_filename
        }
    }

    if controller_type == 'ctrnn' and ctrnn_size is not None:
        metadata['ctrnn_size'] = ctrnn_size

    np.save('best_genome.npy', overall_best_genome)
    print("Best genome also saved to 'best_genome.npy' (legacy)")

    metadata_filename = f"{output_dir}/metadata_{timestamp}.json"
    with open(metadata_filename, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"\n{'='*60}")
    print(f"MULTI-RUN DATA SAVED SUCCESSFULLY ({controller_type.upper()})")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}/")
    print(f"Number of runs: {len(all_best_fits)}")
    print(f"Controller type: {controller_type}")
    if controller_type == 'ctrnn' and ctrnn_size:
        print(f"CTRNN size: {ctrnn_size}")
    print(f"Best genome (overall): {genome_filename}")
    print(f"All best genomes: {all_genomes_filename}")
    print(f"All best fitness values: {all_best_fits_filename}")
    print(f"All best histories: {all_best_histories_filename}")
    print(f"All avg fitness histories: {all_avg_fits_filename}")
    print(f"Metadata: {metadata_filename}")
    print(f"{'='*60}\n")

    return metadata


def save_run_data(ea, generations, popsize, demesize, recomb_prob, mutate_prob,
                  units_per_layer, duration, overall_best_genome, overall_best_fitness,
                  output_dir='data', controller_type='feedforward', ctrnn_size=None):
    """
    Save all relevant data from a single evolutionary algorithm run.

    Args:
        controller_type: 'feedforward' or 'ctrnn'
        ctrnn_size: Size of CTRNN (only used if controller_type='ctrnn')
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    genome_filename = f"{output_dir}/best_genome_{timestamp}.npy"
    np.save(genome_filename, ea.best_final)

    max_fitness_filename = f"{output_dir}/max_fitness_{timestamp}.npy"
    np.save(max_fitness_filename, ea.best_history)

    mean_fitness_filename = f"{output_dir}/mean_fitness_{timestamp}.npy"
    np.save(mean_fitness_filename, ea.avg_history)

    metadata = {
        'timestamp': timestamp,
        'controller_type': controller_type,
        'generations': generations,
        'popsize': popsize,
        'demesize': demesize,
        'recomb_prob': recomb_prob,
        'mutate_prob': mutate_prob,
        'units_per_layer': units_per_layer,
        'duration': duration,
        'total_evaluations': generations * popsize,
        'overall_best_fitness': float(overall_best_fitness),
        'final_mean_fitness': float(np.mean(ea.fitness_history)),
        'final_max_fitness': float(ea.best_history[-1]) if len(ea.best_history) > 0 else 0.0,
        'genome_size': len(overall_best_genome),
        'files': {
            'best_genome': genome_filename,
            'max_fitness': max_fitness_filename,
            'mean_fitness': mean_fitness_filename
        }
    }

    if controller_type == 'ctrnn' and ctrnn_size is not None:
        metadata['ctrnn_size'] = ctrnn_size

    np.save('best_genome.npy', overall_best_genome)
    print("Best genome also saved to 'best_genome.npy' (legacy)")

    metadata_filename = f"{output_dir}/metadata_{timestamp}.json"
    with open(metadata_filename, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"\n{'='*60}")
    print(f"DATA SAVED SUCCESSFULLY ({controller_type.upper()})")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}/")
    print(f"Controller type: {controller_type}")
    if controller_type == 'ctrnn' and ctrnn_size:
        print(f"CTRNN size: {ctrnn_size}")
    print(f"Best genome: {genome_filename}")
    print(f"Max fitness history: {max_fitness_filename}")
    print(f"Mean fitness history: {mean_fitness_filename}")
    print(f"Metadata: {metadata_filename}")
    print(f"{'='*60}\n")

    return metadata


def load_and_create_controller(genome_path, metadata_path=None):
    """
    Load a genome and create the appropriate controller.

    Args:
        genome_path: Path to the saved genome .npy file
        metadata_path: Optional path to metadata .json file

    Returns:
        controller: Either NeuralNet or CTRNN instance
        controller_type: 'feedforward' or 'ctrnn'
        metadata: Dictionary of metadata
    """
    import neural_net as nn

    genome = np.load(genome_path)

    if metadata_path:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        base_name = os.path.basename(genome_path)
        timestamp = base_name.split('_')[-1].replace('.npy', '')
        metadata_path = os.path.join(os.path.dirname(genome_path),
                                     f"metadata_{timestamp}.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        else:
            raise ValueError("Metadata file not found. Please provide metadata_path.")

    controller_type = metadata.get('controller_type', 'feedforward')
    units_per_layer = metadata['units_per_layer']

    if controller_type == 'feedforward':
        controller = nn.NeuralNet(units_per_layer)
        controller.set_weights(genome)
    elif controller_type == 'ctrnn':
        ctrnn_size = metadata.get('ctrnn_size', units_per_layer[1])
        input_size = units_per_layer[0]
        output_size = units_per_layer[2]

        controller = nn.NeuralNet.CTRNN(ctrnn_size, input_size, output_size)
        controller.setParameters(genome, WeightRange=10.0, BiasRange=10.0,
                                 TimeConstMin=0.1, TimeConstMax=5.0)
        controller.initializeState(np.zeros(ctrnn_size))
    else:
        raise ValueError(f"Unknown controller type: {controller_type}")

    return controller, controller_type, metadata
