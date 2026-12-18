from __future__ import print_function
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from system_paras import *

print('pytorch version:', torch.__version__)

# DNN network for memory
class CNNModel(nn.Module):
    def __init__(self, input_size, kernal_size, output_size):
        super(CNNModel, self).__init__()
        self.input_size = input_size
        self.kernal_size = kernal_size
        self.output_size = output_size
        
        # 第一个卷积层
        self.conv1 = nn.Conv1d(in_channels=int(input_size/kernal_size), out_channels=32, 
                               kernel_size=kernal_size, stride=1, padding=0)
        
        # 计算第一层卷积后的特征图大小
        conv1_output_size = kernal_size - kernal_size + 1  # 无填充时的输出大小
        
        # 动态调整后续卷积层的设计，确保特征图尺寸足够
        # 添加填充以保持特征图大小
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, 
                               kernel_size=2, stride=1, padding=1)  # 添加padding=1
        
        # 计算第二层卷积后的特征图大小
        conv2_output_size = conv1_output_size + 2*1 - 2 + 1  # 有填充时的输出大小
        
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, 
                               kernel_size=2, stride=1, padding=1)  # 添加padding=1
        
        # 计算第三层卷积后的特征图大小
        conv3_output_size = conv2_output_size + 2*1 - 2 + 1  # 有填充时的输出大小
        
        # 动态计算展平后的大小
        flattened_size = 128 * conv3_output_size
        
        # 全连接层
        self.fc1 = nn.Linear(flattened_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        
    def forward(self, x):
        # 确保输入张量的形状正确 [batch, input_size/kernel_size, kernel_size]
        bs = x.size(0)
        x = x.view(bs, int(self.input_size/self.kernal_size), self.kernal_size)
        
        # 卷积层
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # 展平
        x = x.view(bs, -1)
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        
        return x

class MemoryDNN:
    def __init__(
        self,
        net,
        kernal_size = 4,
        learning_rate = 0.01,
        training_interval=10, 
        batch_size=100, 
        memory_size=1000,
        loss_compute_interval=10,
        epochs = 1,
        output_graph=False,
        use_gpu = True  # 添加GPU使用选项
    ):

        self.net = net                              # the size of the DNN, e.g., net = [num_vehicles*kernal_size, 256, 128, num_vehicles*2]
        self.kernal_size = kernal_size,
        self.training_interval = training_interval      # learn every #training_interval
        self.lr = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.loss_compute_interval = loss_compute_interval
        self.epochs = epochs
        self.use_gpu = use_gpu  # 是否使用GPU
        
        # store all binary actions
        self.enumerate_actions = []

        # store # memory entry
        self.memory_counter = 0

        # store training cost
        self.cost_his = []
        
        # test loss
        self.test_loss_memory = np.zeros(loss_compute_interval)
        self.test_cost_his = []

        # initialize zero memory [h, m]
        self.memory = np.zeros((self.memory_size, self.net[0] + self.net[-1]))  # save the input and output of the DNN in the memory

        # construct memory network
        self._build_net()
        
        # 设置设备(GPU/CPU)
        self.device = torch.device('cuda' if torch.cuda.is_available() and self.use_gpu else 'cpu')
        if self.device.type == 'cuda':
            print(f"使用GPU: {torch.cuda.get_device_name(0)}")
            print(f"可用GPU数量: {torch.cuda.device_count()}")
            print(f"当前GPU内存使用: {torch.cuda.memory_allocated(0)/1024**2:.1f} MB")
            print(f"当前GPU内存缓存: {torch.cuda.memory_reserved(0)/1024**2:.1f} MB")
        else:
            print("使用CPU进行计算")
        
        self.model = self.model.to(self.device)
        
        # 如果有CUDA支持，但GPU内存不足，处理可能的CUDA内存错误
        try:
            test_tensor = torch.zeros(1, 1).to(self.device)
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("警告: GPU内存不足，切换到CPU模式")
                self.device = torch.device('cpu')
                self.model = self.model.to(self.device)
            else:
                raise e
        

    def _build_net(self):
        kz = int(self.kernal_size[0])
        
        # 创建PyTorch模型
        self.model = CNNModel(input_size=self.net[0], 
                              kernal_size=kz, 
                              output_size=self.net[-1])
        
        # 定义优化器和损失函数
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.BCELoss()

    def encode(self, h, m, m_pred):
        """
        h : input of the DNN, shape = (self.net[0],)
        m : the optimal action, shape = (self.net[-1],)
        m_pred : output of the DNN, shape = (self.net[-1],)
        """
        # 将numpy数组转换为PyTorch张量
        h_tensor = torch.from_numpy(h).float().to(self.device)
        m_tensor = torch.from_numpy(m).float().to(self.device)
        
        # 确保m_pred是一维数组，而不是二维数组
        if isinstance(m_pred, np.ndarray) and m_pred.ndim > 1:
            m_pred = m_pred.squeeze()  # 移除多余的维度
    
        m_pred_tensor = torch.from_numpy(m_pred).float().to(self.device)
    
        # 确保张量具有相同的维度 - 这是关键修复
        if m_pred_tensor.dim() > m_tensor.dim():
            m_pred_tensor = m_pred_tensor.squeeze()  # 降维
        elif m_tensor.dim() > m_pred_tensor.dim():
            m_tensor = m_tensor.unsqueeze(0)  # 升维
        
        # remember the test loss 
        idx0 = self.memory_counter % self.loss_compute_interval
        loss = self.criterion(m_pred_tensor, m_tensor)
        self.test_loss_memory[idx0] = loss.item()
        
        # replace the old memory with new memory
        idx = self.memory_counter % self.memory_size
        self.memory[idx, :] = np.hstack((h, m))
        self.memory_counter += 1
        
        # train the DNN after every training_interval slots
        if self.memory_counter > 0 and self.memory_counter % self.training_interval == 0:
            self.learn()
            if self.memory_counter > self.loss_compute_interval:
                self.test_cost_his.append(np.mean(self.test_loss_memory))
            else:
                self.test_cost_his.append(np.mean(self.test_loss_memory[:self.memory_counter]))
               

    def learn(self): 
        # 将模型设置为训练模式
        self.model.train()
        
        # sample batch memory from all memory
        mem_size = min(self.memory_counter, self.memory_size)
        sample_index = np.random.choice(mem_size, size=self.batch_size)
        batch_memory = self.memory[sample_index, :]
        
        h_train = batch_memory[:, 0: self.net[0]]
        if isSklearnScalerActivated:
            try:
                scaler.fit(self.memory[:mem_size, 0: self.net[0]]) 
                h_train = scaler.transform(h_train)
            except Exception as e:
                print(f"Scaler训练错误: {e}")
    
        kernal_size = int(self.kernal_size[0])
        h_train = h_train.reshape(-1, int(self.net[0]/kernal_size), kernal_size)
        m_train = batch_memory[:, self.net[0]:]
    
        # 转换为PyTorch张量
        h_train_tensor = torch.from_numpy(h_train).float().to(self.device)
        m_train_tensor = torch.from_numpy(m_train).float().to(self.device)
        
        # 创建DataLoader
        train_dataset = TensorDataset(h_train_tensor, m_train_tensor)
        train_loader = DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # 训练模型
        total_loss = 0
        batch_count = 0
        
        # 对整个数据集训练一次
        for inputs, targets in train_loader:
            # 前向传播
            outputs = self.model(inputs)
            
            # 确保输出和目标具有相同的维度
            if outputs.dim() > targets.dim():
                outputs = outputs.squeeze()
            elif targets.dim() > outputs.dim():
                outputs = outputs.unsqueeze(0)
                
            loss = self.criterion(outputs, targets)
            
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
        
        # 计算平均损失
        self.cost = total_loss / (batch_count if batch_count > 0 else 1)
        assert(self.cost > 0)
        self.cost_his.append(self.cost)

    def decode(self, h, k = 1, num_vehicles = 10): 
        '''
        h : output of the CNN 
        k : # of sample actions to generate
        '''
        # 将模型设置为评估模式
        self.model.eval()
        
        # to have batch dimension when feed into pytorch model
        h = h.reshape(1, -1)  # 首先将h展平为一维数组，然后添加批次维度
    
        # 确保h的形状正确，并在必要时填充或截断
        kernal_size = int(self.kernal_size[0])
        input_channels = int(self.net[0]/kernal_size)
        
        # 转换为PyTorch张量
        h_tensor = torch.from_numpy(h).float().to(self.device)
        
        # 使用PyTorch模型进行预测
        with torch.no_grad():
            # 获取模型输出，确保返回一维数组
            output = self.model(h_tensor)
            m_pred = output.cpu().numpy()
            
            # 确保m_pred只有一个维度 (批次维度)
            if m_pred.ndim > 2:
                m_pred = m_pred.squeeze(1)
                
        assert np.all(m_pred >= 0) and np.all(m_pred <= 1), "m_pred must be in range (0,1)"

        return (m_pred, self.gen_actions(m_pred[0], k))   # generate a list of k binary feasible actions
    
    
    def knm(self, m, k = 1):
        '''
        return k order-preserving binary actions
        '''
        m_list = []
        # generate the ﬁrst binary ofﬂoading decision 
        m_list.append(1*(m>0.5))
        
        if k > 1:
            # generate the remaining K-1 binary ofﬂoading decisions 
            m_abs = abs(m-0.5)
            idx_list = np.argsort(m_abs)[:k-1]
            for i in range(k-1):
                if m[idx_list[i]] >0.5:
                    m_list.append(1*(m - m[idx_list[i]] > 0))
                else:
                    m_list.append(1*(m - m[idx_list[i]] >= 0))

        return m_list
    
    
    def gen_one_action(self, m):
        '''
        m : the probability vector (output of the CNN)
        return one feasible offloading decision 
        '''
        n_vehicles = num_vehicles
        limit_Edge = limit_channel_EDGE
        limit_bs = limit_channel_BS

        alpha = m[:n_vehicles].copy()
        idx_list = alpha.argsort()[::-1][:limit_Edge]
        alpha[:] = 0; alpha[idx_list] = 1

        beta = m[n_vehicles:].copy()
        if dual_connectivity == False:     # if dual connectivity is not used, one vehicle can connect to only one MEC server at a time
            beta[alpha==1] = -np.inf 
        idx_list = beta.argsort()[::-1][:limit_bs]
        beta[:] = 0; beta[idx_list] = 1
        if dual_connectivity == False: 
            assert np.sum(alpha*beta) == 0, 'Dual connectivity not used: alpha and beta cannot be 1 simultaneously'
        return np.hstack((alpha, beta)) 
        
        
    def gen_actions(self, m, k):
        m_list = []
        m_list.append(self.gen_one_action(m))       # genererate the first action, purely based on the output of the NN  
        if k > 1 :    # generate the remaining K-1 actions, based on balance between exploration and exploitation
            for i in range (k-1):
                m_list.append(self.gen_one_action( m + np.random.normal(loc=0, scale=stdvar_gen_action, size=(len(m),)) ))
        return np.unique(m_list, axis=0) 
    
    
    def opn(self, m, k= 1):
        return self.knm(m,k) + self.knm(m+np.random.normal(0,1,len(m)),k)
    
    
    def knn(self, m, k = 1):
        # list all 2^N binary offloading actions
        if len(self.enumerate_actions) == 0:
            import itertools
            self.enumerate_actions = np.array(list(map(list, itertools.product([0, 1], repeat=self.net[0]))))

        # the 2-norm
        sqd = ((self.enumerate_actions - m)**2).sum(1)
        idx = np.argsort(sqd)
        return self.enumerate_actions[idx[:k]]
        
    def save_memory(self, filepath):
        """
        保存当前内存数据到指定文件

        参数:
        filepath: 保存文件的路径
        """
        try:
            memory_data = {
                'memory': self.memory,
                'memory_counter': self.memory_counter,
                'cost_his': self.cost_his,
                'test_cost_his': self.test_cost_his
            }
        
            # 确保目录存在
            directory = os.path.dirname(filepath)
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"创建目录: {directory}")
        
            from utils import save_data
            save_data(memory_data, filepath)
            print(f"内存数据已保存到: {filepath}")
            print(f"保存了 {self.memory_counter} 条内存记录")
        except Exception as e:
            print(f"保存内存数据时出错: {e}")
    
    def save_model(self, json_path, weights_path):
        """
        保存模型结构和权重到指定文件
        
        参数:
        json_path: 保存模型结构的JSON文件路径
        weights_path: 保存模型权重的文件路径
        """
        try:
            # 保存模型结构为JSON
            import json
            model_architecture = {
                'net': self.net,
                'kernal_size': self.kernal_size[0] if isinstance(self.kernal_size, tuple) else self.kernal_size
            }
            with open(json_path, 'w') as f:
                json.dump(model_architecture, f)
            
            # 保存模型权重
            torch.save(self.model.state_dict(), weights_path)
            
            print(f"模型结构已保存到: {json_path}")
            print(f"模型权重已保存到: {weights_path}")
        except Exception as e:
            print(f"保存模型时出错: {e}")
    
    def load_model(self, json_path, weights_path):
        """
        从文件加载模型结构和权重
        
        参数:
        json_path: 模型结构的JSON文件路径
        weights_path: 模型权重的文件路径
        """
        try:
            # 加载模型结构
            import json
            with open(json_path, 'r') as f:
                model_architecture = json.load(f)
            
            # 重新创建模型
            self.net = model_architecture['net']
            self.kernal_size = (model_architecture['kernal_size'],)
            self._build_net()
            
            # 加载模型权重
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            
            print(f"已从 {json_path} 和 {weights_path} 加载模型")
        except Exception as e:
            print(f"加载模型时出错: {e}")
        
    def plot_cost(self):
        import matplotlib.pyplot as plt
        plt.figure()    # create a figure 
        plt.plot(np.arange(len(self.cost_his))*self.training_interval, self.cost_his)
        plt.ylabel('Training Loss')
        plt.xlabel('Time Frames')
        plt.show()



