import numpy as np
from scipy.optimize import minimize
from scipy.special import lambertw
from utils import *                     # Load utility functions  
from system_paras import *              # Load system parameters

class Server: 
    def __init__(self, ncores = 1, nchannels = 1):   
        self.ncores = ncores
        self.nchannels = nchannels
        self.uplink_alloc   = np.zeros((num_vehicles, time_max))       # uplink bandwidth allocation  
        self.downlink_alloc = np.zeros((num_vehicles, time_max))       # downlink bandwidth allocation 
        self.qlen           = np.zeros((num_vehicles, time_max))       # 每个车辆的队列长度
        self.fcpu = np.zeros((num_vehicles, time_max))                 # 为每个车辆分配的CPU周期，用于计算卸载的任务
        self.pw_comput = np.zeros(time_max)                            # 用于计算卸载任务的能耗
        self.pw_commun = np.zeros(time_max)                            # 用于通信的能耗
        self.vq_qlen_penalty = np.zeros((num_vehicles, time_max))      # 虚拟队列，用于当队列长度超过特定阈值时的惩罚
        trace_rng = np.random.default_rng(random_seed + 20260307)
        self.edge_error_trace = trace_rng.uniform(-error_level, error_level, size=(num_vehicles, time_max)) if error_level > 0 else np.zeros((num_vehicles, time_max))
        
    
    def opt_task_offloading(self, Qi_vec, Li_vec, VQ_local, VQ_remote, hi_vec, hi_BS_vec, alpha, beta):
        '''
        Arguments: 
        Qi_vec      : shape = (num_vehicles,), 每个车辆的队列长度
        Li_vec      : shape = (num_vehicles,), 每个车辆的远程队列长度
        hi_vec      : shape = (num_vehicles,), 每个车辆的信道增益（EDGE链路）
        hi_BS_vec   : shape = (num_vehicles,), 每个车辆的信道增益（BS链路）
        alpha       : shape = (num_vehicles,), EDGE链路的上行关联，如果=1 -> 车辆与EDGE链路关联
        beta        : shape = (num_vehicles,), BS链路的上行关联，如果=1 -> 车辆与mBS链路关联

        Returns: 
        offvol_opt  : shape=(num_vehicles,), 每个车辆的最优卸载任务量
        pTx_vehicle : shape=(num_vehicles,), 每个车辆用于传输卸载任务的功率消耗
        bw_Edge_opt : shape = (num_vehicles,), 每个车辆的上行带宽分配（EDGE链路）
        bw_mbs_opt  : shape = (num_vehicles,), 每个车辆的上行带宽分配（mBS链路）
        '''        
        V = Vlyapunov 
        tau = slot_len
        psi = psi_vehicle
        
        def find_offvol(bw_tmp, link_association, Qi, Qi_real, Li, W, h, N0, delay_coeff_bits=0.0):
            '''
            Function: 在给定EDGE和mBS带宽分配的情况下，找到最优卸载任务量
            Args: 
                bw_tmp              : EDGE或mBS的带宽分配（临时值）
                link_association    : 给定链路的上行关联
                Qi                  : 每个车辆的队列长度，包括虚拟队列
                Qi_real             : 每个车辆的实际队列长度，不包括虚拟队列
                W                   : 给定链路的总带宽
                h                   : 给定链路的信道增益
                N0                  : 给定链路的噪声功率
            Return:
                offvol_opt          : 给定链路的最优卸载任务量
            '''
            offvol_opt = np.zeros(num_vehicles)                    # offvol_opt: optimal setting for the offloading volume  
            for id in range(0,num_vehicles):
                if link_association[id] == 1:
                    qdiff_eff = Qi[id] - Li[id] - delay_coeff_bits
                    if qdiff_eff > 0:   # otherwise, offvol_opt[t] = 0  as default
                        offvol_opt[id] = W * bw_tmp[id] * tau * \
                            np.log2( qdiff_eff*W*bw_tmp[id]*tau*h[id] / (V*psi[id]*np.log(2)*N0) )
                        assert offvol_opt[id]!=np.nan or offvol_opt[id]!=np.inf, "offvol_opt[id] is not a number"
                else:   # Qi[id] <= Li[id]
                    offvol_opt[id] = 0 
            
            # For adjustment if needed 
            capacity = link_association*W*bw_tmp*tau*np.log2(1 + (pTx_max*h)/(N0))     # channel capacity in bits 
            offvol_max = np.min([capacity, Qi_real], axis=0)      # equivalent: offvol_max = np.where(capacity <= Qi_vec, capacity, Qi_vec)   
            offvol_min = link_association*W*BW_ALLOC_MIN*tau*np.log2(1 + (pTx_max*h)/(N0)) 
            
            # Readjust offvol_opt if needed 
            offvol_opt = np.where(offvol_opt >= offvol_min, offvol_opt, offvol_min)  
            offvol_opt = np.where(offvol_opt <= offvol_max, offvol_opt, offvol_max)
            
            return offvol_opt
        
        def find_bw_alloc(offvol_tmp, link_association, W, h, N0):
            '''
            Function: 在给定卸载任务量的情况下，找到最优带宽分配
            Args: 
                offvol_tmp      : 卸载任务量（临时值）
                link_association: EDGE或mBS链路的上行关联
                h               : 给定链路的信道增益
                W               : 给定链路的总带宽
                N0              : 给定链路的噪声功率
            Return: 
                feasible        : 是否存在可行解
                bw_opt          : 给定链路的最优带宽分配
                lambd_opt       : 给定链路的最优拉格朗日乘子
            '''
            num_vehicle = np.sum(link_association)   # no. of vehicles that are associated to the link 
            bw_min = BW_ALLOC_MIN                 # minimum for bandwidth allocation
            bw_max = 1 - (num_vehicle-1)*BW_ALLOC_MIN    # maximum for bandwidth allocation  

            # In the case that opt EDGE link -> opt mBS link, offvol_tmp of the mBS link could be 0
            # In that case, if offvol_tmp[i] = 0 -> set link_association[i] = 0
            link_association_cp = link_association.copy()
            link_association_cp[offvol_tmp==0] = 0 
            
            # Find lambd_max and lambd_min 
            right = psi*N0*offvol_tmp*np.log(2)*2**(offvol_tmp/(W*bw_max*tau))/(h*W*tau*bw_max**2)
            left = psi*N0*offvol_tmp*np.log(2)*2**(offvol_tmp/(W*bw_min*tau))/(h*W*tau*bw_min**2)
            lambd_min = np.max(right[link_association_cp==1])
            lambd_max = np.min(left[link_association_cp==1])
            assert lambd_min>0 and lambd_max>0, "Lambda min and max should be positive"
            
            def solve_bw_alloc_given_lambd(lambd, offvol, h, N0):
                '''
                Function: find bw_opt given lambd (Langrangian multiplier)
                '''
                bw_thres = offvol/(W*tau*np.log2(1 + (pTx_max*h)/(N0)))    # shape=(num_vehicles,)
                bw_opt = np.zeros(num_vehicles)
                for i in range(num_vehicles):
                    if offvol[i] > 0: 
                        a = offvol[i]*np.log(2)/(W*tau)
                        c = lambd*h[i]*W*tau/(psi[i]*N0*offvol[i]*np.log(2))
                        assert c > 0, "c should be positive"
                        bw_opt[i] = np.max([a/(2*lambertw(a*np.sqrt(c)/2).real), bw_min])
                bw_opt = np.where(bw_opt >= bw_thres, bw_opt, bw_thres)
                
                return bw_opt
            
                        
            # Check wheher the Lagrangian equation is solvable with lambd_max 
            # (i.e., can find a feasible solution for bw_Edge so that sum(bw_alloc) <= 1))) 
            # If not sovable with lambd_max -> terminate the WHILE loop 
            feasible = True 
            bw_test = solve_bw_alloc_given_lambd(lambd_max, offvol_tmp, h, N0)
            if lambd_min > lambd_max or np.sum(bw_test) > 1: 
                feasible = False 
            
            # Find the best lambd so that sum(bw_alloc) is closest to 1
            iter_cnt = 0 
            lambd_lb = lambd_min
            lambd_ub = lambd_max 
            lambd_til = 0.5*(lambd_lb+lambd_ub)
            bw_tmp = np.zeros(num_vehicles)
            while(feasible==True and iter_cnt<ITERATION_MAX_lambd):    # loop until the problem is feasible and iter<iter_max 
                lambd_til = 0.5*(lambd_lb+lambd_ub)
                iter_cnt += 1
                bw_tmp = solve_bw_alloc_given_lambd(lambd_til, offvol_tmp, h, N0)
                if np.sum(bw_tmp) > 1: 
                    lambd_lb = lambd_til
                else: 
                    lambd_ub = lambd_til 
                # the constraint sum(bw)<=1 is satisfied -> break the loop  
                if np.abs(np.sum(bw_tmp) - 1) <= epsilon_kkt_lambd: 
                    break 
            
            # Readjust bw_tmp in range [bw_min, bw_max]
            bw_opt = bw_tmp.copy()
            for i in np.where(link_association==1)[0]:
                bw_opt[i] = np.min([bw_tmp[i], bw_max])
                bw_opt[i] = np.max([bw_opt[i], bw_min])
                
            return (feasible, bw_opt, lambd_til) 
        
        def solve_GS(link_association, Qi, Qi_real, Li, W, h, N0, delay_coeff_bits=0.0):
            '''
            使用find_offvol()和find_bw_alloc()函数解决EDGE或mBS链路的问题
            Parameters: 
                link_association: EDGE或mBS链路的上行关联
                Qi              : 每个车辆的队列长度，包括虚拟队列
                Qi_real         : 每个车辆的实际队列长度，不包括虚拟队列
                h               : 给定链路的信道增益
                W               : 给定链路的总带宽
                N0              : 给定链路的噪声功率
            Returns:
                bw_opt          : 给定链路的最优带宽分配
                offvol_opt      : 给定链路的最优卸载任务量
            '''
            # if Qi_real=0 -> no need to solve the problem, bw_opt=any, offvol_opt=0
            converged = True if np.all(Qi_real[link_association==1]==0) else False
            
            # Initiate optimal solution for offloading volume (b)
            bw_alloc_0 = link_association/link_association.sum()         # equal bandwidth allocation for EDGE link
            offvol_0 = find_offvol(bw_alloc_0, link_association, Qi, Qi_real, Li, W, h, N0, delay_coeff_bits=delay_coeff_bits)
            
            def cal_fval(Qi, Li, link_association, bw_alloc, offvol, W, h, N0):
                fval = 0 
                for i in range(num_vehicles):
                    if link_association[i]==1:
                        fval += (-1)*(Qi[i]-Li[i])*offvol[i] + V*psi[i]*(2**(offvol[i]/(W*bw_alloc[i]*tau))-1)*(N0/h[i])
                return fval  
            
            # For tracking the best solution so far 
            bw_opt = bw_alloc_0.copy()
            offvol_opt = offvol_0.copy()
            fval_opt = cal_fval(Qi, Li, link_association, bw_opt, offvol_opt, W, h, N0)
            
            iter_cnt = 0      # count the number of iterations
            while converged==False and iter_cnt < ITERATION_MAX_GaussSeidel:
                feasible, bw_alloc_1, lambd = find_bw_alloc(offvol_0, link_association, W, h, N0)
                if feasible==False:
                    break 
                offvol_1 = find_offvol(bw_alloc_1, link_association, Qi, Qi_real, Li, W, h, N0, delay_coeff_bits=delay_coeff_bits)
                
                # Track the best-so-far solution 
                fval_tmp = cal_fval(Qi, Li, link_association, bw_alloc_1, offvol_1, W, h, N0)
                if fval_tmp < fval_opt:
                    bw_opt = bw_alloc_1.copy(); offvol_opt = offvol_1.copy(); fval_opt = fval_tmp
                
                # Terminate if the solution converges
                converged = np.allclose(bw_alloc_0, bw_alloc_1, atol=atol_bw, rtol=rtol_bw)
                bw_alloc_0 = bw_alloc_1.copy(); offvol_0 = offvol_1.copy()
                iter_cnt += 1
            
            return (fval_opt, bw_opt, offvol_opt)

        # Solve the problem for all links, using the function solve_GS()
        Qi_sum = Qi_vec + VQ_local
        Li_sum = Li_vec + VQ_remote
        # 回传时延建模：D_backhaul ~ N(mean, jitter_std^2)，并映射为等效排队惩罚（bits）
        if enable_backhaul_delay:
            sampled_backhaul_delay = np.random.normal(backhaul_delay_mean, backhaul_delay_jitter_std)
            sampled_backhaul_delay = np.clip(sampled_backhaul_delay, 0.0, slot_len * 0.95)
            delay_coeff_bits = backhaul_delay_penalty_scale * sampled_backhaul_delay * Amean
        else:
            sampled_backhaul_delay = 0.0
            delay_coeff_bits = 0.0

        fval_Edge, bw_Edge_opt, offvol_Edge_opt = solve_GS(alpha, Qi_sum, Qi_vec, Li_sum, bw_total_Edge, hi_vec, sigma_sq_Edge, delay_coeff_bits=0.0)
        fval_mbs, bw_mbs_opt, offvol_mbs_opt = solve_GS(beta, Qi_sum-offvol_Edge_opt, Qi_vec-offvol_Edge_opt, np.zeros(num_vehicles), bw_total_mbs, hi_BS_vec, sigma_sq_mbs, delay_coeff_bits=delay_coeff_bits)
        if dual_connectivity == False: 
            assert np.sum(bw_Edge_opt*bw_mbs_opt)==0, "Error: one vehicle cannot connect to both EDGE and mBS"
            assert np.sum(offvol_Edge_opt*offvol_mbs_opt)==0, "DC not activated: one vehicle cannot connect to both EDGE and mBS at the same time"
        assert np.sum(bw_Edge_opt) <= 1+BW_ALLOC_MIN*num_vehicles, "Error: sum(bw_Edge) > 1"
        assert np.sum(bw_mbs_opt) <= 1+BW_ALLOC_MIN*num_vehicles, "Error: sum(bw_mbs) > 1"
        offvol_opt = offvol_Edge_opt + offvol_mbs_opt

        # calculate pTx for each vehicle
        pTx_vehicle_Edge = np.zeros(num_vehicles)
        pTx_vehicle_mbs = np.zeros(num_vehicles)
        for i in range(0,num_vehicles): 
            if alpha[i] == 1:
                pTx_vehicle_Edge[i] = (2**(offvol_Edge_opt[i]/(bw_total_Edge * bw_Edge_opt[i] * tau)) - 1) * (sigma_sq_Edge) / hi_vec[i] 
            if beta[i] == 1:
                pTx_vehicle_mbs[i] = (2**(offvol_mbs_opt[i]/(bw_total_mbs * bw_mbs_opt[i] * tau)) - 1) * (sigma_sq_mbs) / hi_BS_vec[i] 
        pTx_vehicle = pTx_vehicle_Edge + pTx_vehicle_mbs 
        assert np.all(pTx_vehicle_Edge <= pTx_max + 1), "pTx_vehicle_Edge > pTx_max"
        assert np.all(pTx_vehicle_mbs <= pTx_max + 1), "pTx_vehicle_mbs > pTx_max"
        
        fval_opt = fval_Edge + fval_mbs 
        return (fval_opt, offvol_Edge_opt, offvol_mbs_opt, bw_Edge_opt, bw_mbs_opt, pTx_vehicle)        # shape = (num_vehicles,)
        
    
    ##### Joint optimization for Remote Computation and Downlink Bandwidth Allocation
    def opt_fcpu_Edge(self, Li_vec, VQ_remote, t=None):
        '''
        Li_vec: shape = (num_vehicles,), remote qlen for each vehicle
        VQ_remote: shape = (num_vehicles,), remote virtual qlen for penalty if qlen > qlen_thres
        error_level: 预测偏差率
        '''
        Li_sum = Li_vec + VQ_remote
    
        # 计算理想的CPU频率
        cpu_freq_optimal_est = np.sqrt(Li_sum*slot_len/(3*kappa*Vlyapunov*psi_Edge*cycles_per_bit))
        cpu_freq_ref = Li_vec * cycles_per_bit / slot_len
        cpu_freq_ub = np.where(cpu_freq_ref <= fcpu_core_Edge_max, cpu_freq_ref, fcpu_core_Edge_max)
        cpu_freq_optimal_est = np.where(cpu_freq_optimal_est < cpu_freq_ub, cpu_freq_optimal_est, cpu_freq_ub)
    
        # 添加预测偏差
        if error_level > 0:
            if t is not None:
                error_factors = self.edge_error_trace[:, t]
            else:
                error_factors = np.zeros_like(Li_vec)
            cpu_freq_optimal = cpu_freq_optimal_est * (1 + error_factors)

            # 上下界保护
            cpu_freq_optimal = np.minimum(cpu_freq_optimal, cpu_freq_ub)
            cpu_freq_optimal = np.maximum(cpu_freq_optimal, 0)
        else:
            cpu_freq_optimal = cpu_freq_optimal_est

        return cpu_freq_optimal
    
    def assign_subchannel_greedy_qlen(self, Qi_vec, Li_vec, VQ_local, VQ_remote):
        '''
        Args: 当前车辆的队列长度
        Return: 每个车辆的子信道分配，alpha: 分配给EDGE，beta: 分配给mBS
        '''
        # qlen_sum =  VQ_local + Qi_vec
        qlen_sum =  VQ_local 
        idx_list = qlen_sum.argsort()[::-1][:(limit_channel_EDGE+limit_channel_BS)] # sorting in descending order
        alpha = np.zeros(num_vehicles); alpha[idx_list[:limit_channel_EDGE]] = 1
        beta = np.zeros(num_vehicles); beta[idx_list[limit_channel_EDGE:]] = 1
        return np.hstack((alpha, beta)).reshape(1,-1)
    
    
    def assign_subchannel_greedy_chgain(self, chgain_Edge, chgain_mbs):
        '''
        Args: 当前车辆的信道增益，分别针对EDGE和mBS
        Return: 每个车辆的子信道分配，alpha: 分配给EDGE，beta: 分配给mBS         
        '''
        idx_list_Edge = chgain_Edge.argsort()[::-1][:limit_channel_EDGE] # indexes in descending order
        alpha = np.zeros(num_vehicles); alpha[idx_list_Edge[:limit_channel_EDGE]] = 1
        
        chgain_mbs_copy = chgain_mbs.copy()
        if dual_connectivity == False: 
            chgain_mbs_copy[idx_list_Edge[:limit_channel_EDGE]] = 0       # vehicles assigned to Edge cannot connect to mbs at the same time 
        idx_list_mbs = chgain_mbs_copy.argsort()[::-1][:limit_channel_BS] # indexes in descending order
        beta = np.zeros(num_vehicles); beta[idx_list_mbs[:limit_channel_BS]] = 1
        return np.hstack((alpha, beta)).reshape(1,-1)
    
    
    def gen_actions_bf(self):
        '''
        使用穷举法生成所有可行的动作
        ''' 
        import itertools
        brute_force = np.array(list(itertools.product([0, 1], repeat=num_vehicles*2)))
        n_col = brute_force.shape[1]
        x = brute_force[:, :n_col//2]
        y = brute_force[:, n_col//2:]
        filter1 = np.sum(x, axis=1) == limit_channel_EDGE
        filter2 = np.sum(y, axis=1) == limit_channel_BS
        if dual_connectivity:
            bf_solutions = brute_force[filter1 & filter2]
        else:
            filter3 = np.all(x + y <= 1, axis=1)
            bf_solutions = brute_force[filter1 & filter2 & filter3]
        return bf_solutions


