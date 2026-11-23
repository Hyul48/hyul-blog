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

# 4. DTFT : Discrte-Time Fourier Transform

이제 시간을 이산화 시켜보자
$$x[n]$$

비주기적인 discrete-time signal의 Fourier Transform이 DTFT이고 연산은 다음과 같다
$$X(e^{j\omega}) = \sum^{\infin}_{n = -\infin}x[n]e^{-j\omega n}$$
갑자기 X안의 변수가 $e^{j\omega}$로 바뀐거에 주목하자.
inverse는 
$$x[n] = {1\over2\pi}\int^{\pi}_{-\pi}X(e^{j\omega})e^{j\omega n}d\omega$$
가 된다.

오일러 공식에 의해 $e^{-j2\pi n} = 1$이라는 사실을 알 고 있을 것이다. 
$$e^{-j(\omega + 2\pi)n} = e^{-j\omega n}e^{-j\omega 2\pi n} = e^{-j \omega n}$$
(갑자기 t $\rightarrow$ n이 되면서 주기가 되는 이유는 n이 정수이기 때문이다.)

따라서 주기성을 갖는다는 것을 알 수 있다.

따라서 시간축을 discrete하게 만들면 frequency domain이 $2\pi$ periodic 해진다.

시간축dl periodic 해진다면 frequency 축이 discrete해진다는 점과 duality를 띄고 있다.

# 5. DTFS : Discrete Time Fourier Series

이제 discrete-time이면서 주기적인 신호를 생각해보자.

$$x[n + N] = x[n]$$
주기가 N이라면 기본 주파수는
$$\omega_0 = {2\pi \over N}$$
이 된다.

DTFS 표현은
$$x[n] = {1 \over N}\sum^{N-1}_{k=0}X[k]e^{{j2\pi kn} / N} $$
$$X[k] = \sum^{N-1}_{n=0}x[n]e^{-{j2\pi kn} / N}$$
이다.
여기서 주목할 점은 CTFS에서는 
$$ -\infin < k < \infin$$
였지만 DTFS에서는 서로 다른 N개의 basis만 존재한다는 것이다.

$$e^{j2\pi(k+N)n/N}=e^{j2\pi kn/N}e^{j2\pi n}=e^{j2\pi kn/N}$$

즉 DTFS에서는 시간축도 periodic, frequency축도 periodic하다는 것을 알 수 있다. 

# 6. DFT : Discrete Fourier Transform
사실 우리가 다루는 신호는 길이가 N개인 sequence가 대부분이다.(컴퓨터로 처리한다면 100%라고 봐도 무방할 것 같은데...)

DFT는 
$$X[k] = \sum^{N-1}_{n=0}x[n]e^{-{j2\pi kn} / N}$$
IDFT는
$$x[n] = {1 \over N}\sum^{N-1}_{k=0}X[k]e^{{j2\pi kn} / N} $$

로 DTFS와 완벽하게 일치하는 것을 알 수 있다. 이로써 "컴퓨터로 FT를 하게되면 신호를 주기적으로 생각한다..."의 의미를 수식적으로 정리해보았다...

# 7. DFT와 Circular Convolution

길이 $N$인 두 신호 $x[n]$, $h[n]$의 DFT를 각각 $X[k]$, $H[k]$라고 하자. 두 DFT의 곱을 IDFT하면 다음 연산이 된다.

$$y_{\mathrm{circ}}[n] = \sum_{m=0}^{N-1}x[m]h[(n-m)\bmod N]$$

이 연산을 **N-point circular convolution**이라고 한다. 인덱스가 $N$을 넘으면 다시 0부터 이어지는 방식이다. 즉, 길이 $N$인 신호가 주기적으로 반복된다고 보고 두 신호를 컨볼루션한 결과다.

따라서

$$x[n] \circledast_N h[n] \xleftrightarrow{\mathrm{DFT}} X[k]H[k]$$

가 성립한다. 여기서 $\circledast_N$은 길이 $N$의 circular convolution을 뜻한다. DFT 영역에서 단순히 곱하는 것은 일반적인 linear convolution이 아니라 이 circular convolution이다.

# 8. Zero-padding으로 Linear Convolution 얻기

길이 $L_x$인 $x[n]$과 길이 $L_h$인 $h[n]$의 **linear convolution** 결과 길이는

$$L_y = L_x + L_h - 1$$

이다. 반면 N-point circular convolution은 길이 $N$인 결과 안에서 인덱스를 순환시키므로, linear convolution의 뒷부분이 앞부분으로 겹쳐 더해질 수 있다.

예를 들어

$$x[n] = [1, 2, 3], \qquad h[n] = [1, 1]$$

의 linear convolution은

$$y[n] = [1, 3, 5, 3]$$

이다. 두 신호를 길이 $3$ 그대로 circular convolution하면 마지막 값 $3$이 처음 값에 겹쳐져

$$y_{\mathrm{circ}}[n] = [4, 3, 5]$$

가 된다. 원하는 linear convolution과 다르다.

이 겹침을 막으려면 두 신호의 길이를 각각 최소

$$N \ge L_x + L_h - 1$$

이 되도록 0으로 채운 뒤 N-point DFT를 계산하면 된다. 위 예제에서는 길이를 $4$로 맞추어

$$x_p[n] = [1, 2, 3, 0], \qquad h_p[n] = [1, 1, 0, 0]$$

로 만든다. 그러면

$$\operatorname{IDFT}_4 \left\{ \operatorname{DFT}_4(x_p) \operatorname{DFT}_4(h_p) \right\} = [1, 3, 5, 3]$$

가 되어 linear convolution과 일치한다.

일반적으로 길이 $N$으로 zero-padding한 두 신호의 circular convolution은 linear convolution 결과를 길이 $N$까지 0으로 채운 것과 같다. 따라서 DFT를 이용해 linear convolution을 계산할 때는 곱셈 전에 적어도 $L_x + L_h - 1$개의 샘플을 확보해야 한다. FFT 기반 컨볼루션에서는 이 조건을 만족하는 크기로 신호를 zero-padding한 뒤 주파수 영역에서 곱한다.

# 9. 실제 신호 처리에서의 Linear / Circular Convolution

실제 시스템에서 다루는 신호는 보통 시간축의 한 지점에서 갑자기 처음으로 되돌아가지 않는다. 그래서 유한 길이 신호를 처리할 때는 끝과 시작을 이어 붙이는 circular convolution보다, 신호의 경계를 순환시키지 않는 linear convolution이 자연스러운 모델인 경우가 많다.

대표적인 예가 **cross-correlation**과 **auto-correlation**이다. 두 연산은 두 신호가 얼마나 비슷한지, 또는 한 신호가 시간 이동된 자기 자신과 얼마나 비슷한지를 지연(lag)에 따라 측정한다. 예를 들어 cross-correlation은 수신 신호 안에서 알려진 송신 신호와 닮은 부분을 찾아 도달 시간이나 시간 지연을 추정하는 데 쓰이고, auto-correlation은 반복 패턴이나 주기성을 찾는 데 활용된다.

유한 길이 신호에 대한 correlation은 linear convolution과 같은 경계 처리를 사용한다. 정의에 따라 부호나 켤레복소수의 위치는 달라질 수 있지만, 한 가지 흔한 convention에서는

$$r_{xy}[\ell] = \sum_n x[n]y^*[n-\ell]$$

로 쓴다. 여기서 $^*$는 복소수 켤레이고, $\ell$은 두 신호 사이의 지연이다. 이 연산은 $x[n]$과 $y^*[-n]$의 linear convolution으로 표현할 수 있다. 따라서 길이가 각각 $L_x$, $L_y$인 두 신호의 전체 correlation 결과 길이는 $L_x + L_y - 1$이다. FFT로 correlation을 계산할 때도 circular wraparound가 원래 결과에 섞이지 않도록 충분히 zero-padding해야 한다.

반면, 무선 통신의 **OFDM(Orthogonal Frequency-Division Multiplexing)** 에서는 채널의 실제 동작은 linear convolution으로 모델링하면서도, 수신기가 다루기 쉬운 circular convolution으로 바꾸는 방법을 사용한다. 채널의 임펄스 응답을 $h[n]$, 송신 신호를 $x[n]$이라고 하면 수신 신호는 잡음을 제외하고

$$y[n] = \sum_{\ell=0}^{L_h-1}h[\ell]x[n-\ell]$$

처럼 표현된다. 채널의 여러 경로를 거친 신호가 서로 다른 시간에 도착하기 때문에 생기는 linear convolution이다.

OFDM 송신기는 각 심볼의 뒤쪽 샘플 일부를 복사해 앞에 붙이는데, 이를 **cyclic prefix (CP)** 라고 한다. CP 길이가 채널 임펄스 응답 길이보다 적어도 $L_h-1$ 샘플 이상이고 수신기가 심볼의 경계를 올바르게 잡았다면, 수신기는 CP를 제거한 뒤 유효 심볼 구간에서 채널의 영향을 N-point circular convolution으로 볼 수 있다. 이때 DFT를 취하면

$$Y[k] = H[k]X[k] + W[k]$$

가 된다. 시간 영역에서 여러 샘플이 섞이던 convolution이 주파수 영역에서는 각 subcarrier별 곱셈으로 분리되는 것이다. 수신기는 알려진 pilot 심볼에서 $X[k]$와 $Y[k]$를 비교해 $H[k]$를 추정하고, 그 추정값을 이용해 데이터 심볼을 보정한다.

즉, OFDM이 자연계의 채널을 circular convolution으로 바꾸는 것은 아니다. 채널 자체는 여전히 linear convolution으로 동작하며, 송신 신호에 cyclic prefix를 덧붙여 수신기의 유효 구간에서 circular convolution 모델이 성립하도록 만드는 것이다. CP가 충분히 길지 않거나 심볼 경계가 어긋나면 이 가정이 깨져 인접 심볼 간 간섭이 생길 수 있다.

# 질문에 대한 추가 내용

## 시험함수로 정의하는 Fourier Transform과 $\sin$의 변환

사인파의 Fourier 적분은 무한한 시간 동안 계속 진동하므로 보통의 적분으로는 수렴하지 않는다. 이때 Fourier Transform을 **분포(distribution, 일반화 함수)** 의 의미로 정의할 수 있다.

분포를 이해하기 위해 **시험함수(test function)** 를 생각해보자. 시험함수 $\varphi$는 신호를 부드럽게 조사하는 도구라고 보면 된다. 보통 함수 $x(t)$를 시험함수로 조사한 결과는

$$\langle x,\varphi\rangle = \int_{-\infty}^{\infty}x(t)\varphi(t)\,dt$$

이다. 분포는 시험함수를 넣으면 숫자를 돌려주는 규칙이다. 예를 들어 디랙 델타는 시험함수의 특정 지점 값을 골라낸다.

$$\langle \delta(\omega-\omega_0),\varphi(\omega)\rangle = \varphi(\omega_0)$$

따라서 델타는 한 점에서 무한대인 보통 함수라기보다, 시험함수에서 그 지점의 값을 뽑아내는 분포다.

일반 함수 $f(t)$의 Fourier Transform이 적분으로 정의된다고 하자. 시험함수 $\varphi(\omega)$를 곱해 주파수에 대해 적분하면

$$\begin{aligned} \langle \mathcal{F}\{f\},\varphi\rangle &= \int_{-\infty}^{\infty} \left(\int_{-\infty}^{\infty}f(t)e^{-j\omega t}\,dt\right) \varphi(\omega)\,d\omega\\ &= \int_{-\infty}^{\infty}f(t) \left(\int_{-\infty}^{\infty}\varphi(\omega)e^{-j\omega t}\,d\omega\right)dt\\ &= \langle f,\mathcal{F}\{\varphi\}\rangle \end{aligned}$$

두 번째 줄은 적분 순서를 바꾼 것이다. 시험함수는 매끄럽고 충분히 빨리 작아지므로, 적절한 조건에서 이 순서 교환이 가능하다. 이 관계는 Parseval 정리라기보다 Fourier Transform의 **쌍대성 관계**다. 여기서 $\langle f,\varphi\rangle$는 두 함수의 곱을 적분하는 짝(pairing)이며, 복소켤레는 붙이지 않는다.

이제 이 관계를 보통의 적분이 수렴하지 않는 $e^{j\omega_0t}$에도 적용할 수 있도록 분포의 Fourier Transform을 정의한다.

$$\langle \mathcal{F}\{T\},\varphi\rangle \triangleq \langle T,\mathcal{F}\{\varphi\}\rangle, \qquad (\mathcal{F}\{\varphi\})(t) = \int_{-\infty}^{\infty}\varphi(\omega)e^{-j\omega t}\,d\omega$$

즉, 왼쪽의 변환된 분포를 직접 적분하는 대신, 오른쪽처럼 원래 분포 $T$에 변환된 시험함수를 넣어 계산한다. $T=e^{j\omega_0t}$인 경우에는

$$\begin{aligned} \langle \mathcal{F}\{e^{j\omega_0t}\},\varphi\rangle &= \langle e^{j\omega_0t},\mathcal{F}\{\varphi\}\rangle\\ &= \int_{-\infty}^{\infty}e^{j\omega_0t} (\mathcal{F}\{\varphi\})(t)\,dt \end{aligned}$$

이다. 이제 시험함수의 역변환 식

$$\varphi(\omega_0) = \frac{1}{2\pi}\int_{-\infty}^{\infty} (\mathcal{F}\{\varphi\})(t)e^{j\omega_0t}\,dt$$

을 쓰면

$$\begin{aligned} \langle \mathcal{F}\{e^{j\omega_0t}\},\varphi\rangle &= 2\pi\varphi(\omega_0)\\ &= \langle 2\pi\delta(\omega-\omega_0),\varphi\rangle \end{aligned}$$

가 된다. 마지막 등식은 델타가 시험함수의 $\omega_0$에서의 값을 골라낸다는 성질을 사용했다. 모든 시험함수 $\varphi$에 대해 두 분포의 작용이 같으므로

$$\mathcal{F}\{e^{j\omega_0t}\} = 2\pi\delta(\omega-\omega_0)$$

라고 쓸 수 있다. 이제 사인파를 복소 지수 두 개로 나누면

$$\sin(\omega_0t) = \frac{e^{j\omega_0t}-e^{-j\omega_0t}}{2j}$$

이므로 Fourier Transform은

$$\begin{aligned} \mathcal{F}\{\sin(\omega_0t)\} &= \frac{1}{2j} \left[ 2\pi\delta(\omega-\omega_0) - 2\pi\delta(\omega+\omega_0) \right]\\ &= \frac{\pi}{j} \left[ \delta(\omega-\omega_0) - \delta(\omega+\omega_0) \right] \end{aligned}$$

가 된다. 즉 사인파의 스펙트럼은 $\omega=\omega_0$와 $\omega=-\omega_0$에 놓인 두 개의 델타다. 두 계수의 부호가 반대인 것은 사인파가 두 복소 지수 성분의 차이로 만들어지기 때문이다.

같은 정의로 시간 영역의 디랙 델타도 변환해보자. 임의의 시험함수 $\varphi(\omega)$에 대해

$$\begin{aligned} \langle \mathcal{F}\{\delta(t)\},\varphi\rangle &= \langle \delta(t),\mathcal{F}\{\varphi\}\rangle\\ &= (\mathcal{F}\{\varphi\})(0)\\ &= \int_{-\infty}^{\infty}\varphi(\omega)\,d\omega\\ &= \langle 1,\varphi\rangle \end{aligned}$$

이므로

$$\mathcal{F}\{\delta(t)\}=1$$

이다. 여기서는 델타의 성질로 함수값을 한 번 취했을 뿐, 발산하는 Fourier 적분을 계산하지 않았다.



## 분포의 의미로 정의되는 다른 Fourier Transform 예

상수 신호도 보통의 Fourier 적분은 수렴하지 않지만, 분포의 의미로는

$$\mathcal{F}\{1\}=2\pi\delta(\omega)$$

이다. 모든 시간에 같은 값을 갖는 신호는 주파수 0 성분만 갖는다는 뜻이다.

또 다른 예는 단위 계단 함수 $u(t)$다. 이 신호는 $t\ge 0$에서 1이므로 보통의 Fourier 적분으로 변환할 수 없지만, 분포의 의미로는

$$\mathcal{F}\{u(t)\} = \pi\delta(\omega) + \operatorname{PV}\left(\frac{1}{j\omega}\right)$$

가 된다. 여기서 $\operatorname{PV}$는 $\omega=0$에서 바로 나누지 않고, 0의 양쪽을 대칭으로 제외한 뒤 극한을 취하는 **주값(principal value)** 을 뜻한다. 델타 항은 계단의 DC 성분을, 주값 항은 시간에 따라 변하는 부분을 나타낸다.

## Fourier Series에서 $T\to\infty$로 보내는 과정

Fourier Series에서 Fourier Transform으로 넘어가는 과정을 이해할 때는, 고정된 사인파의 주기를 무한대로 늘린다고 생각하면 안 된다. 대신 비주기 신호의 길이 $T$ 구간을 잘라내고, 그 구간을 반복해 주기 신호로 만든다고 생각하자.

$$x_T(t)=x(t),\qquad -\frac{T}{2}\le t < \frac{T}{2}$$

이 구간을 주기적으로 반복한 신호의 Fourier Series 주파수 간격은

$$\Delta\omega = \frac{2\pi}{T}$$

이다. $T$가 커질수록 주파수 성분 사이의 간격이 좁아진다. Fourier Series의 합은 이때 점점 촘촘해지는 주파수 성분들을 더하는 것이고, 적절한 조건에서는 그 합이 Fourier Transform을 이용한 적분으로 이어진다.

예를 들어 $x(t)$가 절대적분가능한 신호라면, 잘라낸 구간이 커질수록 그 신호의 Fourier 적분은 원래 $x(t)$의 Fourier Transform에 가까워진다. 이처럼 이 과정에는 **비주기 신호를 점점 긴 구간에서 관찰한다**는 전제가 있다.

반면, 처음부터 주기가 $T_0$인 사인파를 계속 같은 사인파로 두면 그 주기는 계속 $T_0$다. 신호가 비주기 신호로 바뀌지 않으므로 스펙트럼도 계속 이산적인 선 스펙트럼으로 남는다. 따라서
$$T\to\infty$$
라는 말만으로 모든 주기 신호의 스펙트럼이 연속 스펙트럼으로 바뀌는 것은 아니다. 어떤 신호들을 어떤 방식으로 극한에 보내는지 먼저 정해야 한다.

### 슬라이더로 보는 Fourier Series에서 Fourier Transform으로의 극한

예제로 $x(t)=1$ ($|t|\le1$), 그 외에는 0인 펄스를 보자. 이 신호의 Fourier Transform은

$$X(\omega)=\int_{-1}^{1}e^{-j\omega t}\,dt = \begin{cases} \dfrac{2\sin\omega}{\omega}, & \omega\ne0\\ 2, & \omega=0 \end{cases}$$

이다. 길이 $T$인 구간을 반복하면 Fourier Series의 주파수 간격은 $\Delta\omega=2\pi/T$가 되고, 계수는

$$c_k(T) = \frac{1}{T}X(k\Delta\omega) = \frac{\Delta\omega}{2\pi}X(k\Delta\omega)$$

가 된다. 길이 $T$마다 반복한 신호는 $x_T(t)=\sum_{m=-\infty}^{\infty}x(t-mT)$로 나타낼 수 있다. 아래 시간 영역 그림은 이 반복 신호를, 주파수 영역 그림은 Fourier Transform $X(\omega)$와 그 주파수 샘플을 보여준다. 시간 영역에서 가운데 진한 펄스는 원래 신호이고, 옅은 펄스들은 주기적으로 복사된 신호다. $T$를 키우면 원래 펄스 모양은 그대로인 채 복사본들이 멀어져, 관찰 구간 안에서는 비주기 신호에 가까워진다. 주파수 영역에서는 막대 간격이 좁아진다. 각 막대의 **면적**은 $\Delta\omega X(k\Delta\omega)=2\pi c_k$다.

<div id="fourier-limit-demo" class="fourier-limit-demo">
  <div class="fourier-limit-controls">
    <label for="fourier-period">주기 $T$: <output id="fourier-period-value">4.0</output></label>
    <input id="fourier-period" type="range" min="4" max="20" step="0.1" value="4" aria-label="주기 T 조절">
    <button id="fourier-period-play" type="button">자동 증가</button>
  </div>
  <p id="fourier-limit-readout" class="fourier-limit-readout" aria-live="polite"></p>
  <div class="fourier-limit-charts">
    <section class="fourier-limit-panel">
      <h4>시간 영역: 반복 신호 $x_T(t)$</h4>
      <canvas class="fourier-limit-time-chart" aria-label="주기 T에 따라 반복 펄스 간격이 달라지는 시간 영역 그래프"></canvas>
      <p class="fourier-limit-caption">진한색은 원래 펄스, 옅은색은 반복된 펄스입니다. 점선은 한 주기의 경계입니다.</p>
    </section>
    <section class="fourier-limit-panel">
      <h4>주파수 영역: Fourier Series 계수</h4>
      <canvas class="fourier-limit-frequency-chart" aria-label="Fourier Transform 곡선과 Fourier Series 주파수 샘플 막대 그래프"></canvas>
      <p class="fourier-limit-caption">곡선: $X(\omega)=2\sin(\omega)/\omega$ · 막대 폭: $\Delta\omega$ · 막대 면적: $2\pi c_k$</p>
    </section>
  </div>
</div>
<style>
  .fourier-limit-demo {
    margin: 1.5rem 0;
    padding: 1rem;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .fourier-limit-controls {
    display: grid;
    grid-template-columns: auto minmax(120px, 1fr) auto;
    align-items: center;
    gap: 0.75rem;
  }
  .fourier-limit-controls label {
    margin: 0;
    white-space: nowrap;
  }
  .fourier-limit-controls input {
    width: 100%;
    accent-color: #2563eb;
  }
  .fourier-limit-controls button {
    padding: 0.35rem 0.7rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--primary);
    background: var(--entry);
    cursor: pointer;
  }
  .fourier-limit-readout,
  .fourier-limit-caption {
    margin: 0.6rem 0;
    font-size: 0.9rem;
  }
  .fourier-limit-charts {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.2fr);
    gap: 1rem;
  }
  .fourier-limit-panel {
    min-width: 0;
  }
  .fourier-limit-panel h4 {
    margin: 0.5rem 0;
    font-size: 1rem;
  }
  .fourier-limit-time-chart,
  .fourier-limit-frequency-chart {
    display: block;
    width: 100%;
    height: 280px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #fff;
  }
  @media (max-width: 760px) {
    .fourier-limit-controls {
      grid-template-columns: 1fr auto;
    }
    .fourier-limit-controls label {
      grid-column: 1 / -1;
    }
    .fourier-limit-charts {
      grid-template-columns: 1fr;
    }
    .fourier-limit-time-chart,
    .fourier-limit-frequency-chart {
      height: 270px;
    }
  }
</style>
<script defer src="/hyul-blog/js/fourier-limit-demo.js"></script>

## Laplace Transform의 ROC와 인과성

Laplace Transform은 Fourier Transform의 커널에 지수 가중치를 더한 형태다.

$$X(s) = \int_{-\infty}^{\infty}x(t)e^{-st}\,dt, \qquad s=\sigma+j\omega$$

여기서 $s=\sigma+j\omega$이고, $e^{-\sigma t}$가 시간 신호에 곱해지는 지수 가중치다. 적분이 수렴하는 $s$의 영역을 ROC라고 한다. $\sigma=0$, 즉 $s=j\omega$로 두면 이 가중치는 1이 되어 Fourier Transform의 적분이 된다. 따라서 **허수축 전체가 ROC에 포함되면**, 그 축에서 Laplace Transform과 Fourier Transform은 같은 결과를 준다.

하지만 모든 신호의 Laplace Transform에 허수축이 포함되는 것은 아니다. 예를 들어 영원히 지속되는 사인파는 양의 시간과 음의 시간에서 모두 적분이 수렴하도록 하는 $\sigma$를 찾을 수 없으므로, 양측 Laplace Transform의 ROC가 없다. 그래도 사인파의 Fourier Transform은 앞에서 설명한 것처럼 델타를 이용한 분포의 의미로 정의할 수 있다. 즉, Fourier Transform이 분포로 존재한다고 해서 반드시 보통의 Laplace Transform과 ROC가 있는 것은 아니다.

마지막으로 **인과성과 변환의 존재 여부는 서로 다른 조건**이다. 인과 시스템은 입력이 들어오기 전에 반응하지 않는 시스템이다. 인과적인 신호라고 해서 Fourier 적분이 반드시 수렴하는 것은 아니다. 예를 들어

$$h(t)=e^{at}u(t),\qquad a>0$$

는 $t<0$에서 0이므로 인과적이지만, 시간이 갈수록 커진다. 이 신호의 Laplace Transform은

$$H(s) = \frac{1}{s-a}, \qquad \operatorname{Re}(s)>a$$

에서 존재한다. 허수축은 이 ROC에 포함되지 않기 때문에 보통의 Fourier 적분은 수렴하지 않는다. 반대로 인과적이면서 BIBO 안정한 시스템은 임펄스 응답이 절대적분가능하므로 Fourier Transform이 존재하고, 허수축도 Laplace ROC에 포함된다.

요약하면, 인과성은 시스템의 시간 방향에 관한 성질이고, Fourier나 Laplace Transform의 존재 여부는 적분의 수렴에 관한 성질이다. 서로 관련은 있지만 같은 조건은 아니다. 다만 인과적인 유리 전달함수 시스템에서는 인과성이 ROC를 정하는 데에도 관여한다.
