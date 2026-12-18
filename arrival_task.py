import numpy as np 
from utils import *                 # Load utility functions 
from system_paras import * 

rng = np.random.default_rng(random_seed)


def _task_seed_folder():
    return os.path.join(tasks_folder, "by_seed")


def build_task_filename(seed=None):
    prefix = f"tasks_seed_{int(seed)}, " if seed is not None else "tasks, "
    return (
        f"{prefix}{task_mode}, Amean={np.min(Amean_vec/1e6):.1f}-{np.max(Amean_vec/1e6):.1f} Mbps, "
        f"(time={total_time}s, slot={slot_len:.2f}s).pickle"
    )


def build_task_filepath(seed=None):
    if seed is None:
        return os.path.join(tasks_folder, build_task_filename(seed=None))
    return os.path.join(_task_seed_folder(), build_task_filename(seed=seed))


def configure_task_generation_seed(seed=None):
    global rng
    effective_seed = random_seed if seed is None else int(seed)
    rng = np.random.default_rng(effective_seed)
    np.random.seed(effective_seed)
    return effective_seed

class ArrivalTask:
    def __init__(self, Amean_vec, num_vehicles, time_max, slot_len) -> None:
        '''
        Amean_vec: average arrival rate of tasks in one second, shape = (num_vehicles,)
        '''
        self.Amean_vec = Amean_vec              # shape = (num_vehicles,)
        self.num_vehicles = num_vehicles 
        self.time_max = time_max
        self.slot_len = slot_len
        if task_mode == 'gaussian':
            # arrpox. Poisson as Normal dist. since lambda is large (>=100)
            scale = 1e6
            mean_sc = np.expand_dims(Amean_vec, axis=1)*slot_len/scale # in kBits
            stddev_kB = np.sqrt(mean_sc) 
            arrival_task = (mean_sc + stddev_kB * rng.standard_normal((num_vehicles, time_max)))*scale # shape = (num_vehicles, time_max)
            self.arrival_task = np.where(arrival_task>0, arrival_task, 1)
        
        elif task_mode == 'uniform': 
            self.arrival_task = rng.uniform(low=0, high=np.mean(Amean_vec*slot_len)*2, size=(num_vehicles, time_max))
        
        elif task_mode == 'poisson': 
            ld = 5 # average number of envents in an interval (e.g., a time frane) 
            task_arrivals = np.zeros((num_vehicles, time_max))
            arrival_per_event = Amean_vec*slot_len/ld  # assuming that the arrival workload per event is   
            for i in range(num_vehicles): 
                task_arrivals[i,:] = arrival_per_event[i] * rng.poisson(lam=ld, size=(time_max,))    
            self.arrival_task = task_arrivals 
        
        
def gen_tasks(seed=None, filepath=None, overwrite=False):
    effective_seed = configure_task_generation_seed(seed)
    filepath = filepath or build_task_filepath(seed=seed)
    target_folder = os.path.dirname(filepath)
    os.makedirs(target_folder, exist_ok=True)

    if os.path.exists(filepath) and not overwrite:
        import warnings
        warnings.warn(f'Data of arrival tasks existed, filepath="{filepath}"')
    else:
        tasks = ArrivalTask(Amean_vec=Amean_vec, num_vehicles=num_vehicles, time_max= time_max, slot_len= slot_len)
        save_data(tasks, filepath)
        print(f'Generated tasks successfully, seed={effective_seed}, filepath="{filepath}"')
    return filepath


if __name__ == "__main__":
    gen_tasks()