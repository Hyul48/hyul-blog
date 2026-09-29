---
title: "DFT와 circular convolution"
description: "DFT와 Circular convolution의 관계"
date: 2026-09-28
weight: 1
math: true
---

다시 블로그를 열심히 시작해보자고 마음 먹었지만... 푸리에 변환을 시작부터 다루는건 너무 깊은 내용이 될 것 같다... 차근차근 채워나가면서 수요가 있다면 다뤄보도록 하겠다.

# 서론

이 글을 찾아왔다면 푸리에 변환이 무엇인지 정도는 알고 있을 것이라 생각한다. 아마 푸리에 변환을 사용하는 대부분의 사람은 코딩을 통해 유한 길이의 이산 신호를 처리하고 있을 것이다.

푸리에 변환을 사용하는 이유는 다양하지만, 대표적으로 **“복잡한 컨볼루션 연산을 주파수 영역에서 간단한 곱셈으로 바꿀 수 있다”**는 장점이 있다.

그런데 아무 생각 없이 컨볼루션을 DFT 영역에서 단순 곱으로 처리해왔다면 한 가지 짚고 넘어갈 것이 있다.

**DFT에서 단순 곱과 대응되는 것은 linear convolution이 아니라 circular convolution이다.**

왜 그런지, 푸리에 변환의 시작부터 차근차근 연결해보자.

# 1. 신호의 분류
신호는 크게 두 가지 기준으로 분류 가능하다
1. 시간축이 연속인가, 이산인가
2. 신호가 주기적인가, 비주기적인가

두 개의 기준으로 신호를 다음과 같이 분리할 수 있다.

| 시간 영역 | 주기 신호 | 비주기 신호 |
|---|---|---|
| Continuous Time | **CTFS** | **CTFT** |
| Discrete Time | **DTFS** | **DTFT** |

DFT는 편의상 나중에 다루도록 하자.

# 2. CTFS -  Continuous-Time Fourier Series

주기가 $T_0$인 연속시간 신호
$$x(t + T_0) = x(t)$$
를 생각해보자.
기본 각주파수는
$$\omega_0 = {2\pi\over T_0}$$
이고, 주기 신호는 복소지수파들의 합으로 표현할 수 있다.
$$x(t) = \sum^{\infin}_{k = -\infin}X_k e^{jk\omega_0t}$$
(여기서부터 막혔다면 푸리에 변환에 대해 다시 공부하고 오시길...)
여기서 Fourier Coefficient($X_k$)는
$$X_k = {1\over T_0}\int_{T_0}x(t)e^{-jk\omega t} dt$$
이다.
여기서 주목할 점은 시간영역에서 주기적인 신호는 주파수 영역에서 불연속하다는 것이다.(기본 주파수와 그의 배수배에 해당하는 주파수에서만 값을 갖게 된다.)
$$\cdots, -2\omega_0, -\omega_0,0,\omega_0, 2\omega_0, \cdots$$

# 3. CTFT : Continuous-Time Fourier Transform

이제 주기를 점점 크게 만들어보자
$$T_0 \rightarrow \infin$$
그러면 기본 각주파수는 0으로 가게되고
$$\omega = {2\pi \over T_0} \rightarrow 0$$

$$\cdots, -2\omega_0, -\omega_0,0,\omega_0, 2\omega_0, \cdots$$
의 간격이 촘촘해지면서 결국 주파수가 연속적으로 변하게 될 거라는 것을 알 수 있다.

$$X(\omega) = \int^{\infin}_{-\infin}x(t)e^{-j\omega t}dt$$

이때 invers CTFT는
$$x(t) = {1\over2\pi}\int^{\infin}_{-\infin}X(\omega)e^{j\omega t}d\omega$$

개념적으로는 CTFT는 CTFS의 비주기 극한으로 이해할 수 있다.
