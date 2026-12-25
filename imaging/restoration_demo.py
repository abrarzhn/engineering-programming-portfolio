"""Demonstrate Wiener restoration using the actual measured PSF and a new synthetic scene."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def transfer(psf, shape):
    psf=np.asarray(psf,dtype=float)
    if psf.ndim!=2 or not np.isfinite(psf).all() or np.any(psf<0) or not np.isclose(psf.sum(),1):
        raise ValueError("Expected a finite nonnegative normalized 2-D PSF")
    if any(s<k for s,k in zip(shape,psf.shape)):
        raise ValueError("PSF exceeds image shape")
    pad=np.zeros(shape)
    pad[:psf.shape[0],:psf.shape[1]]=psf
    for axis,size in enumerate(psf.shape):
        pad=np.roll(pad,-(size//2),axis=axis)
    return np.fft.fft2(pad)


def wiener(image,psf,k):
    if not np.isfinite(k) or k<=0:
        raise ValueError("Regularization must be positive")
    h=transfer(psf,image.shape)
    return np.fft.ifft2(np.conj(h)*np.fft.fft2(image)/(np.abs(h)**2+k)).real


def scene(n=192):
    """A generated optical resolution target with edges, discs and line pairs."""
    y,x=np.mgrid[:n,:n]
    image=np.full((n,n),.12)
    image[(x>20)&(x<82)&(y>22)&(y<82)]=.83
    image[((x-133)**2+(y-52)**2)<26**2]=.85
    image[(x>24)&(x<168)&(y>108)&(y<167)]=.22
    for k,width in enumerate([2,3,5,8]):
        left=30+34*k
        window=(x>=left)&(x<left+28)&(y>=114)&(y<160)
        image[window]=np.where((x[window]-left)//width%2==0,.9,.12)
    return image


def psnr(a,b):
    return float(-10*np.log10(np.mean((a-b)**2)))


def run(seed=42):
    psf=np.loadtxt(ROOT/"results/measured_psf.csv",delimiter=",")
    sharp=scene()
    blur=np.fft.ifft2(np.fft.fft2(sharp)*transfer(psf,sharp.shape)).real
    noisy=blur+np.random.default_rng(seed).normal(0,.0052,sharp.shape)
    restored=wiener(noisy,psf,.0014)
    return sharp,noisy,restored,psnr(sharp,noisy),psnr(sharp,restored)


if __name__=="__main__":
    *_,blur,restored=run()
    print(f"Generated resolution target, measured PSF: blurred {blur:.2f} dB; Wiener {restored:.2f} dB")
    print("New synthetic example, separate from the historical unseen-scene metrics.")
