# TD3 in [Stable Baseline 3](https://stable-baselines3.readthedocs.io/)

TD3是一种DDPG算法的进阶实现，由藤本、斯科特、赫科·冯·霍夫和戴夫米格共同发表在
[Addressing Function Approximation Error in Actor-Critic Methods(2018).](https://arxiv.org/pdf/1802.09477.pdf)。
对其论文的解读可以参考[这篇知乎文档](h``ttps://zhuanlan.zhihu.com/p/47182584)。

Stable Baseline 3中将其作为Off Policy Algorithm的一个子类实现，而主要的
Actor-Critic的神经网络，都被封装进了TD3 Policy类。尽管从算法意义上，critic
网络是基于Q的，因此不算policy的一部分，但是Stable Baseline 3应该是出于代码
重用的角度，仍将Q一并封装进入了policy。以下的所有policy，均指代码里这种**对**
**actor-critic的整体抽象**，而非单独actor所用来决定action的部分。

简而言之，从代码实现的角度，TD3作为一个Actor-Critic的算法，以共使用了
六个神经网络，即`actor target`（下文用AT代指）、`actor`（下文用A代指）、
两个`critic target`（下文用CT1、CT2分别代指）和两个`critic`（下文用C1、
C2分别代指）。此外，TD3 Policy还提供一个成为Q1的接口，这个接口内部
运行的就是C1神经网络。

这篇文章接下来将主要介绍TD3的training过程，和调用、封装TD3过程中的注意事项。
有关TD3的基类——Off Policy Algorithm和Base Algorithm的分析，可以参考右侧
Navigation bar里面的其他页面。

***

## 1. Training in TD3

Training由TD3中的Train函数实现，被Learn函数调用。每一次Training会连续进行
`gradient step`步，每一`gradient step`会并行地处理`batch size`个sample，
称为一个batch。

对于每一个batch，TD3都会用它来更新C1或C2网络。每隔`delay`步，才会更新一次A网络。
同时会更新CT1、CT2、AT网络。

### 1.1 更新C1、C2网络

### 1.2 更新A网络

### 1.3 同步C1、C2到CT1、CT2，和A到AT

## 2. 使用中的注意点

### 2.1 创建时传入Policy的类而非Policy的实例

### 2.2 保证predict的第一个输出的shape与env的step的输入一致

### 2.3 Callback

### 2.4 应当封装使用原生的`Actor`和`ContinuesCritic`类来实现自己的`TD3Policy`

#### 2.4.1 储存和重用网络参数

#### 2.4.2 Q1 Forward就是C1

#### 2.4.3 Polyak Update