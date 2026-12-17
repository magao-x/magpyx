#Imports
from astropy.io import fits
from datetime import datetime, timezone
import glob
from magpyx.utils import ImageStream,indi_send_and_wait, get_indi_client, INDI_TIMEOUT_SEC
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from scipy.optimize import curve_fit

#Construct the Radial Profile Model
def radial_profile(data, center):
    x, y = np.indices((data.shape))
    r = np.sqrt((x - center[0])**2 + (y - center[1])**2)
    r = r.astype(np.int)

    tbin = np.bincount(r.ravel(), data.ravel())
    nr = np.bincount(r.ravel())
    radialprofile = tbin / nr
    return radialprofile 

#Formula for a half gaussian
def gaussian_func(x, a, x0, sigma,c):
    return a * np.exp(-(x-x0)**2/(2*sigma**2)) + c

def gaus(x,a,sigma):
    return a*np.exp(-(x)**2/(2*sigma**2))

#Annotates peak of the Gaussian
def annot_max(xplot,gaussian_func, popt, ax=None):
    xmax = xplot[np.argmax(gaussian_func(xplot, *popt))]
    ymax = gaussian_func(xplot, *popt).max()
    text= "x={:.3f}, y={:.3f}".format(xmax, ymax)
    if not ax:
        ax=plt.gca()
    bbox_props = dict(boxstyle="square,pad=0.3", fc="w", ec="k", lw=0.72)
    arrowprops=dict(arrowstyle="->",connectionstyle="arc")
    kw = dict(xycoords='data',textcoords="axes fraction",
              arrowprops=arrowprops, bbox=bbox_props, ha="right", va="top")
    ax.annotate(text, xy=(xmax, ymax), xytext=(0.8,0.75), **kw)
    
#Annotates full width half max
def annot_fwhm(xplot,gaussian_func, popt, ax=None):
    xfwhm = xplot[gaussian_func(xplot, *popt) < gaussian_func(xplot, *popt).max() / 2].min()
    yfwhm = gaussian_func(xplot, *popt).max()/2
    text= "x={:.3f}, y={:.3f}".format(xfwhm, yfwhm)
    if not ax:
        ax=plt.gca()
    bbox_props = dict(boxstyle="square,pad=0.3", fc="w", ec="k", lw=0.72)
    arrowprops=dict(arrowstyle="->",connectionstyle="arc")
    kw = dict(xycoords='data',textcoords="axes fraction",
              arrowprops=arrowprops, bbox=bbox_props, ha="right", va="top")
    ax.annotate(text, xy=(xfwhm, yfwhm), xytext=(0.8,0.5), **kw)
    
#Fit Image
#Plots the radial profile and the half Gaussian fit of the image
def fit(img, display=False):
    center = np.unravel_index(img.argmax(), img.shape)
    rad_profile = radial_profile(img, center)
    
    x_pos = np.linspace(0, len(rad_profile), len(rad_profile), endpoint=False)
    sigmaguess = x_pos[rad_profile < rad_profile.max() / 2].min()/2.355*2
    initialguess = [rad_profile.max() - rad_profile.min(), 0, sigmaguess, rad_profile.min()] #[a, x0, sigma,c] = [amplitude, center shift, fwhm term, background]
    xplot = np.linspace(0,75,5000)
        
    try:
        popt, pcov = curve_fit(gaussian_func, x_pos, rad_profile, p0=initialguess)
        peak = gaussian_func(xplot, *popt).max()
        is_good = True
    except RuntimeError:
        is_good = False
        peak = np.max(img)
    
    if display:
        ax = plt.subplot(111)
        ax.plot(rad_profile[0:75], label='Radial Profile')
        if is_good == True:
            ax.plot(xplot, gaussian_func(xplot, *popt),color= 'green',linestyle= 'dashed', label='Gaussian Fit')
        plt.xlabel('Radius (pixels)')
        plt.ylabel('Counts')
        plt.title(f'Gaussian Fit and Radial Profile')
        ax.legend()
                
        annot_max(xplot,gaussian_func, popt)
        annot_fwhm(xplot,gaussian_func, popt)

        plt.show()

    return peak

#Analysis of Peaks
def analysis(all_positions, images, threshold=0.5, camera=None, savefigure=False, outpath=None, display=False):
    all_peaks = []
    for i, img in enumerate(images):
        peak = fit(img)
        all_peaks.append(peak)
    all_peaks = np.asarray(all_peaks)
    max_peak = max(all_peaks)
    goodindices = all_peaks > (threshold*max_peak) #throws out images with peak values less than threshold*maximum peak
    peaks = all_peaks[goodindices]
    positions = all_positions[goodindices]
    
    z = np.polyfit(positions,peaks,2) #2nd order polynomial fit
    p = np.poly1d(z)
    min_pos = np.min(positions)
    max_pos = np.max(positions)
    N = 1000
    positions2 = np.linspace(min_pos,max_pos,N)
    y = p(positions2)
    focus_pos_idx = np.argmax(y)
    focus_pos = positions2[focus_pos_idx]
    if display:
        plt.scatter(positions,peaks)
        plt.plot(positions2,y,"r")
        plt.xlabel('Positions (mm)')
        plt.ylabel('Peak Value of Frame')
        dateTimeObj = datetime.now(timezone.utc)
        if camera is not None:
            title = f'Peaks_{camera}_{dateTimeObj.strftime("%Y-%m-%d-at-%H-%M-%S")}-UTC'
        else:
            title = f'Peaks_{dateTimeObj.strftime("%Y-%m-%d-at-%H-%M-%S")}-UTC'
        plt.title(title)
        plt.show()
        plt.text(0.5, 0.1, f'Best Focus Position: {np.around(focus_pos, decimals=4)} mm', verticalalignment='bottom', horizontalalignment='center', transform=plt.gca().transAxes)
        if savefigure==True:
            peak_path = f'{outpath}/{title}.png'
            plt.savefig(peak_path)
            print(peak_path)
        print(f'That maximum peak is {np.around(np.max(p(positions2)), decimals=2)} counts')
        print(f'The camera should move to position {np.around(focus_pos, decimals=4)} mm')
    return focus_pos

#Main Loop through camera positions
def acquire_data(client, positions, camera='camsci1', stage='stagesci1', outpath=None, number=1, sequence=1):
    camstream = ImageStream(camera)
    images = []
    raw_images = []
    for n in range(sequence):
        for i, p in enumerate(positions):
            print(f'Going to {p} mm on {stage}')
            command_stage(client, f'{stage}.position.target', p)
            print('Grabbing images and performing background subtraction')
            raw_img = np.median(camstream.grab_many(number),axis=0)
            height = raw_img.shape[0]
            width = raw_img.shape[1]
            slice1 = raw_img[0:3,0:3] #top left
            slice2 = raw_img[0:3,width-3:width] #top right
            slice3 = raw_img[height-3:height,0:3] #bottom left
            slice4 = raw_img[height-3:height,width-3:width] #bottom right
            median = np.median([slice1,slice2,slice3,slice4])
            img = raw_img-median
            images.append(img)
            raw_images.append(raw_img)
    if outpath is not None:
        dateTimeObj = datetime.now(timezone.utc)
        full_path = os.path.join(outpath, f'focuscube_{camera}_{dateTimeObj.strftime("%Y-%m-%d-at-%H-%M-%S")}-UTC.fits')
        fits.writeto(full_path, np.array(raw_images))
        print(full_path)
    return images

def command_stage(client, indi_triplet, value):
    command_dict = {indi_triplet : value}
    indi_send_and_wait(client, command_dict, tol=1e-2, wait_for_properties=True, timeout = 60)
    
#ACTUAL FOCUS SCRIPT
def auto_focus_realtime(camera='camsci1', stage='stagesci1', start=0, stop=None, steps=50, exposure=None, threshold=0.5,
                        savefigure=False, outpath=None, number=1, sequence=1, indi_port = 7624):
    client = get_indi_client('localhost', indi_port)  #start INDI client
    if exposure is not None:
        command_dict = {f'{camera}.exptime.target' : exposure}
        indi_send_and_wait(client, command_dict, tol=1e-2, wait_for_properties=True, timeout = 30) #if exptime arg is given INDI will change the camera to that exptime
    if stop is None:
        client.get_properties_and_wait([f'{stage}.position'], timeout_sec=INDI_TIMEOUT_SEC)
        stop = client.devices[stage]['position']._elements['target'].max #if no stop arg given then it will grab max stage value from INDI
    positions = np.linspace(start,stop,steps)
    data_cube = acquire_data(client, positions, camera=camera, stage=stage, outpath=outpath, number=number, sequence=sequence) #capture/bg subtract images
    all_positions = np.tile(positions,sequence)
    focus_pos = analysis(all_positions, data_cube, threshold=threshold, camera=camera, savefigure=savefigure, outpath=outpath, display=True) #find best focus
    print('The camera is moving to best focus')
    command_stage(client, f'{stage}.position.target', focus_pos)
    print('The camera is at best focus')
    if outpath is not None:
        camstream = ImageStream(camera)
        focus_img = camstream.grab_latest()
        dateTimeObj = datetime.now(timezone.utc)
        full_path = os.path.join(outpath, f'focusimg_{camera}_{dateTimeObj.strftime("%Y-%m-%d-at-%H-%M-%S")}-UTC.fits')
        fits.writeto(full_path, focus_img)
        print(full_path)
        camstream.close()

#Console Entry Point
def main():
    import argparse
    parser = argparse.ArgumentParser()

    #parser.add_argument('shmim_name', type=str, help='Name of shared memory name')
    parser.add_argument('-f', '--filepath', type=str, help='File Path')
    parser.add_argument('-c', '--camera', type=str, help='Camera Shared Memory Image')
    parser.add_argument('--start', type=float, default = 0, help='Starting Stage Position')
    parser.add_argument('--stop', type=float, default = None, help='Ending Stage Position')
    parser.add_argument('--steps', type=int, default = 50, help='Number of Steps')
    parser.add_argument('-exp', '--exposure', type=float, default = None, help='Exposure Time')
    parser.add_argument('-t', '--threshold', type=float, default = 0.5, help='Threshold of Peak Values')
    parser.add_argument('-save', '--savefigure', action='store_true', help='Saving Peaks Plot')
    parser.add_argument('-o','--outpath', type=str, default ='.', help='Path (directory name) where we should save plots and data, default current dir')
    parser.add_argument('-n','--number', type=int, default = 1, help='Number of Images')
    parser.add_argument('-s','--sequence', type=int, default = 1, help='Number of Sequences')
    args = parser.parse_args()
    if args.filepath is not None and args.camera is not None:
        print('Cannot provide both a file path and a camera')
        sys.exit(1)
    elif args.filepath is None and args.camera is None:
        print('Camera or file path must be provided')
        sys.exit(1)
    elif args.filepath is not None:
        print(args)
        data_cube = fits.getdata(args.filepath)
        if args.stop is None:
            stop = 75
        else:
            stop = args.stop
        positions = np.linspace(args.start,stop,args.steps)
        analysis(positions, data_cube, threshold=args.threshold, savefigure=args.savefigure, outpath=args.outpath, display=True)
    elif args.camera is not None:
        print(args)
        stage_name = args.camera.replace('cam','stage')
        auto_focus_realtime(camera=args.camera, stage=stage_name, start=args.start, stop=args.stop,
                            steps=args.steps, exposure=args.exposure, threshold=args.threshold,
                            savefigure=args.savefigure, outpath=args.outpath, number=args.number,
                            sequence=args.sequence, indi_port = 7624)