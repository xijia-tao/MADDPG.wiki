# TD3类的基类

## 1. Off-Policy Algorithm

### 初始化阶段

1. 创建lr-scheduler，默认是常函数。lr-scheduler的参数应当是训练进行程度的
百分数，输出那个程度下的learning rate。默认的函数不会管输入，一律输出预设的
learning rate
1. 通过Policy类创建Policy对象，载入device。其参数为observation space、
action space、lr-scheduler和额外参数（通过kwarg形式传入）。
1. 初始化replay buffer，参数为size、observation space、action space和
是否需要内存优化（即：压缩）

### 训练阶段

1. set up learning，调用super的此方法，在基类方法中，会初始化训练的参数，
比如说训练步数的计数器。
1. 循环total training steps步，每一个循环中：
    1. 收集rollouts
    1. 调用Train函数（必须由sub class override，不然会error）

### 收集Rollout

整个步骤会循环若干episode或者steps。Episode跟steps的区别是，episode
包含从一个随机初始点开始知道env is done之前的所有steps。所以，循环
N episode会比循环N steps多很多samples。

1. 调用policy predict，获得action
1. normalize、加noise和clip
1. 将action喂给env的step，获得observation、reward
1. 把初始observation、新observation、action和对应reward放入buffer

---

## 2. Base Algorithm

### 初始化

1. 记录policy的类，从而方便子类创建新的Policy对象。
1. 从Gym里创建env
1. 如果指定了monitor，则将env封装进入monitor，以方便debug
1. wrap env：
    1. 将多个env放入vector，使得model可以同时train多个env
    1. **注意**：要求env的observation space和action space必须有
shape和ndtype的attribute。

### 其他函数和takeaway

1. Learn方法是abstract的，由子类实现
1. predict就是调用env的predict
1. policy base只用于记录policy class（应该是最基类的policy类，比如TD3 Policy）
1. env的observation和action必须有shape和ndtype，因为会用它们来创建一个
DummyVectorizedEnv来封装多个env，实现向量化支持
1. evaluate env是与env相匹配的另一个env（即，输入输出维度都一样，基本就是
同一个env），用来进行测试（和transfer learning）

