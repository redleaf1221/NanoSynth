# Nano Synth

使用匹配追踪算法进行纳米采音.即仅通过一系列"原子"在不同时间以不同强度播放,近似任意给定音频.

由DeepSeek V4 Pro完成.我只负责挥鞭子.

## 用法

#### mp_analyze.py

分析音频,输出包含原子种类,播放时间与强度的事件序列.带GPU加速.

`python mp_analyze.py '.\input\目标音频.wav' '.\atoms\原子1.wav' '.\atoms\原子2.wav' ...(更多原子)... -o 'outputs\analyze输出.json'`

剩余参数见python文件.

#### mp_synthesize.py

根据事件列表与原子,合成出对应音频.

`python np_synthesize.py .\outputs\analyze输出.json .\synth\合成.wav`

## 杂谈

这个项目有什么意义?

~~没什么意义~~

本项目受冰与火之舞(ADOFAI)圈内对"虚空采音"的围剿,以及一个大意为"对音频进行FFT会发现在任意频率上都有振幅所以怎么采都合理"的相关评论启发.
最开始的设计是在过零点处放置note,这显然不可行,生成的事件列表无法还原原音频.
在与~~♿~~LLM激烈交流后,采用了匹配追踪算法,并逐步优化性能.

理论上,你可以将本项目输出的事件列表转换为一个ADOFAI谱面,它会自己播放音乐,不幸的是因为Unity的音频通道限制,这是不可能的.

但是这是最**精确**而**完美**的采音.

btw I play ~~大雪花~~Terrasphere 32nd note ver. (虽然我是彩笔打不过)

我是觉得-2谱,艺术家授权什么的无所谓啦,打那个"-2谱"和对着Terrasphere在桌子上用手指敲32分音符也没什么本质不同.

有人能禁止我对着音乐敲手指或者抖腿吗..音游不就是起源自这个吗...

## LICENSE

AGPL-3.0
