# Introduction

MADDAPG, it might be more straight to be written as "MA-DDPG", identifying
it as the **multi-agent version** of DDPG. The corresponding ideology was
summarized as "decentralized execution, centralized training." No existing
implementation open-sourced on GitHub were found utilizing the 
[Stable Baseline 3](https://stable-baselines3.readthedocs.io)
(a.k.a. SB3) which wields PyTorch as the AI library. Therefore, we create
this project and aim to implement a robust and adaptable version of MADDPG
with SB3. 

### DDPG

The DDPG we used as the base algorithm is actually the 
[TD3 algorithm in SB3](https://stable-baselines3.readthedocs.io/en/master/modules/td3.html). 

[TD3](https://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1802.09477)
is an widely-used extension of DDPG, which uses some tricks to enhance the performance. 

### Multi-agent Concerns

TD3 was single-agent model. Therefore, some tricks are used to tackle the issue, including:

1. Customized both A&C networks;
1. Expand _Q_ which is of shape (Batch Size, 1) to shape (Batch Size, 1, _N_); N 
stands for number of agetns;
1. Use a wrapper to wrap the MA environment so that it can be trained as if it is 
a single-agent one, and
1. Customized the replay buffer to store interactions with an extra agent dimension. 

## Start Up

We recommend you to read the following pages which explains the implementations and
the ideologies underlying the project. We hope those can be helpful. 

1. **[TD3 in SB3](https://github.com/wwwCielwww/MADDPG/wiki/Base-Classes-of-TD3)**

   Implementation of TD3 in 
   [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (a.k.a. SB3)

   TD3 在 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 中
   的实现，将有助于帮助理解为什么我们需要做上面那些更改

   Two sections are contains: 
   * [Off-Policy Algorithm as Base Class of TD3](https://github.com/wwwCielwww/MADDPG/wiki/Base-Classes-of-TD3#1-off-policy-algorithm)
   * [Base Algorithm as Base Class of Off-Policy Algorithm](https://github.com/wwwCielwww/MADDPG/wiki/Base-Classes-of-TD3#2-base-algorithm)

   包含两部分内容：[TD3的Off Policy基类](https://github.com/wwwCielwww/MADDPG/wiki/Base-Classes-of-TD3#1-off-policy-algorithm)和
   [Off Policy的基类](https://github.com/wwwCielwww/MADDPG/wiki/Base-Classes-of-TD3#2-base-algorithm)

1. **[Our Implementation](#)** 

   This explains our implementations to you (and of course, why we do so) 
   We also include some justification for our codes to illustrate we strictly
   follow the idea of the original paper.   

   我们的代码实现的解析，并且试图证明我们的实现还原了论文中的思想。

1. **[Adapt to Other Environments](#)** 

   If you want to set up your own multi-agent environment, this page can
   be your guideline, demonstrating you how to construct and adapt your
   environment. 
   
   如果需要其他的Multi Agent的环境，如何构建和适配。

## Collaboration

For details, you are recommended to go through our 
Wiki pages first. 

_We appologize that currently only the simplified Chinese
version is provided. We promise that the English version
will later be prepared as well._

### Code structure

* `maddpg.py` is the core implementation of the algorithm, which encapsulates a
TD3 object inside and invoke the corresponding TD3 methods for training and
evaluating. 
* `env_wrapper.py` implements the wrapper for multi-agent environments and
the vectorized multi-agent environment which support multiple multi-agent
wrapper in the same time. 
* `ma_policy.py` implements the actor-critic algorithm for multi-agent settings, 
which is corresponding to the core of the paper.
* `main.py` implements a demo based on `Pong-Duel` environment from `ma-gym`
* The rest files which are ended with `_test` suffix are unit tests, all based
on the `unittest` module. 

_**TODO**_