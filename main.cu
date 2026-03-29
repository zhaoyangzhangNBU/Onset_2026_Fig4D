// Created by Zhaoyang Zhang 8/10/2022
// Copyright 2020 Zhaoyang Zhang. All rights reserved.

// Bifurcations of Paras on G_Na, G_si, G_to and G_K1
// Spike-and-dome P2R, and PVCs
// With I_to of LRd_94 model in this program

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

#pragma mark PROBLEM CONSTANTS
////////////////////////////////////////////////////////////////////////////////
// Problem constants
////////////////////////////////////////////////////////////////////////////////

#ifndef  		Device_NUM		
#define 		Device_NUM		0					//Select GPU or not
#endif
	
#define 		PARA_NUM		10	
	
//---------------------- Paras Scan ---------------------
#ifndef 		PARAM
#define  		PARAM			G_Na
#endif	

#ifndef 		PARAM1
#define  		PARAM1			0.0
#endif		

#ifndef 		PARAM2
#define  		PARAM2			1.0
#endif		

// Paras
#ifndef 		G_Na_opt
#define  		G_Na_opt		23.0 
#endif		

#ifndef 		G_si_opt
#define  		G_si_opt		0.09
#endif	

#ifndef 		G_to_opt
#define  		G_to_opt		0.0
#endif		

#ifndef 		G_K1_opt
#define  		G_K1_opt		0.6047
#endif			

#ifndef 		G_K_opt
#define         G_K_opt         0.282
#endif	

//Tissue Settings
#define 		Length       	302					//The total number of cells in the tissue (Length-2)
#define 		EAD_length		51					//The total number of cells in long APD end
#define 		NDIM      		10					//The dimension of single cell dynamics (10)
#define 		ETM      		10					//The Max Number of EAD
#define         Num_sti     	6					//The number of cells under Stimulus

//GPU blocks and threads
#define 		size_x			11
#define 		size_y			11
#define  		Blocknum     	(size_x*size_y)  	//The number of Paralleled Processes
#define  		x_min          	500.0
#define  		x_max          	1500.0
#define  		y_min          	0.280
#define  		y_max          	0.350
#define  		x_per          	((x_max-x_min)/(size_x-1.0))
#define  		y_per          	((y_max-y_min)/(size_y-1.0))
#define  		x_D1           	(x_min+(idy-(idy/size_x)*size_x)*x_per)
#define  		y_D1           	(y_min+(idy/size_x)*y_per)
#define  		x_D            	(x_min+(i-(i/size_x)*size_x)*x_per)
#define  		y_D            	(y_min+(i/size_x)*y_per)

// Format of Data Recording
#define 		Vshift       	10.0
#define 		tshift       	10.0
#define 		Lfactor      	8

// Simulation options
#define 		t_STI			100.0
#define 		M_STIM        	30.0
#define 		STIM_OCT      	2.0 
#define 		vdrg          	-72.0 
#define 		vdrg2          	-72.0 
#define 		BCL           	4000.0
#define 		N_PREPACE     	3
#define 		Interval      	1500.0

// Euler constants
#define 		HT            	0.01
#define 		STEP          	800000
#define 		TEMPO         	0

// Diffusion constant
#define 		DIFF            0.0010
#define 		DX              0.015

#define 		L				Length 
#define 		v1				V
#define 		dt				HT

#include "kernel.cu"
//#include "ECG.cu"

////////////////////////////////////////////////////////////////////////////////
//! update the variables
////////////////////////////////////////////////////////////////////////////////
__global__ void update(double *state_var,double *vnew,
		double Fsti,int stim_site, int clamp, double T_time,
		double *APD, int *APD_gate,
		int *EAD_gate, int *EAD_times, double *EAD_amp,double *EAD_min,double *EAD_max,
		int *EAD_count,double *v_takeoff, double *EAD_period, int *EAD_times_pause, 
		double driving, int Para, double *d_Para_set, double Para1,
		int *APD_count, double *APD_time)
{     		
		double Itot,dv,G_Na,G_si,G_to,G_K1,G_K,DI;
		double tau_m_f,tau_h_f,tau_j_f,m_shift,h_shift,tau_d_f,tau_f_f,d_shift;
		int idx=threadIdx.x, idy=blockIdx.x; 
	
		if(idy<Blocknum)
		{
				if(idx>0&&idx<Length-1)
				{
						G_to  = 0.0e0;
						G_K1  = 0.6047e0*0.40e0;
						DI	  = x_D1;  		 //X
						
						if(idx<EAD_length) 
						{
								G_Na	= 23.0e0;
								G_si	= 0.150e0;
							
								tau_m_f	= 1.0e0;
								tau_h_f	= 1.0e0;
								tau_j_f	= 1.0e0;
								m_shift	= 0.0e0;
								h_shift	= 0.0e0;
							
								tau_d_f	= 0.30e0;
								tau_f_f	= 0.50e0;
								d_shift	= 0.0e0;
							
								G_K     = 1.0e0;
						}
						else
						{
								G_Na	= d_Para_set[idy+Blocknum*0];
								G_si	= d_Para_set[idy+Blocknum*1];
							
								tau_m_f	= d_Para_set[idy+Blocknum*2];
								tau_h_f	= d_Para_set[idy+Blocknum*3];
								tau_j_f	= d_Para_set[idy+Blocknum*4];
								m_shift	= d_Para_set[idy+Blocknum*5];
								h_shift	= d_Para_set[idy+Blocknum*6];
							
								tau_d_f	= d_Para_set[idy+Blocknum*7];
								tau_f_f	= d_Para_set[idy+Blocknum*8];
								d_shift	= d_Para_set[idy+Blocknum*9];
							
								G_K     = 1.0e0;
							
								G_si	= y_D1;
							
								//G_Na	= y_D1*23.0e0;  		//Y 
								//PARAM	= Para1;				//X
						}
						// Paras for Bifurcation (long APD end)
						
						Itot=comp_current(state_var,idx,idy,G_Na,G_si,G_to,G_K1,G_K,
								tau_m_f,tau_h_f,tau_j_f,m_shift,h_shift,
								tau_d_f,tau_f_f,d_shift);
						
						//********************  Stimulus  **********************
						if(Para==2&&idx<Num_sti)
								dv = -Itot + Fsti;
						else
								dv = -Itot;
						//S1
						if(idx<Num_sti&&T_time>APD_time[idy]+DI&&T_time<APD_time[idy]+DI+STIM_OCT)
								dv = -Itot + M_STIM; 					
						//Stimulus 2 (Extra)
						
						if(idx==1)
								vnew[idx+Length*idy]=state_var[pos(0,idx,idy)]+ dv*dt +
										DIFF*dt*(state_var[pos(0,idx+1,idy)]+state_var[pos(0,idx,idy)]-2.0*state_var[pos(0,idx,idy)])/(DX*DX); 
						else if(idx==Length-2)
								vnew[idx+Length*idy]=state_var[pos(0,idx,idy)]+ dv*dt +
										DIFF*dt*(state_var[pos(0,idx,idy)]+state_var[pos(0,idx-1,idy)]-2.0*state_var[pos(0,idx,idy)])/(DX*DX); 
						else
								vnew[idx+Length*idy]=state_var[pos(0,idx,idy)]+ dv*dt +
										DIFF*dt*(state_var[pos(0,idx+1,idy)]+state_var[pos(0,idx-1,idy)]-2.0*state_var[pos(0,idx,idy)])/(DX*DX); 
				}
								
				//The APDs and PVCs
				//Recording APDs 
				if(APD_gate[idx+Length*idy]==0&&v1<vdrg2&&vnew[idx+Length*idy]>vdrg2)  //UP
				{
						APD_gate[idx+Length*idy]=1;
						if(idx==Length-5) 
						{
								if(T_time>APD_time[idy]+DI-1.0&&T_time>10.0) EAD_times_pause[idy]=EAD_times_pause[idy]+1; //count EAD times
								if(T_time>APD_time[idy]+DI-1.0&&T_time>10.0) APD[0+Length*idy]=T_time;
						}
				}
				if(APD_gate[idx+Length*idy]==1&&v1>vdrg&&vnew[idx+Length*idy]<vdrg) APD_gate[idx+Length*idy]=0; //DOWN
				if(APD_gate[idx+Length*idy]==1) APD[idx+Length*idy]=APD[idx+Length*idy]+dt; 
				//vdrg=-62.0 //or -72.0
				
				APD_time[idy]=Interval*(N_PREPACE-1.0)+t_STI;
				//Time point 0

				__syncthreads();
				V=vnew[idx+Length*idy];
		}
}
////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int pace_count=0;
////////////////////////////////////////////////////////////////////////////////

int main(int argc, char **argv) 
{
		double const Para1=atof(argv[1]);
		if(Device_NUM==1)
		{
				// ------------------- Input arguments, selecting the GPU ----------------   
				int CudaDevice=0;	
				if(argc>=2) 
				{
					int Device=atoi(argv[2]);	// Argument #1: cuda device (default: 0)
					if(Device>=0)
					CudaDevice=Device;	
				}
				cudaSetDevice(CudaDevice);
				//-------------------------------------------------------------------------
		}

		FILE *fileopen1,*fileopen2;
		char fileSpec1[100],fileSpec2[100];
		snprintf(fileSpec1, 100, "Tissue_%g.dat",Para1);
		fileopen1=fopen(fileSpec1,"w");
		snprintf(fileSpec2, 100, "T_map_%g.dat",Para1);
		fileopen2=fopen(fileSpec2,"w");
		
		double T_time,Fsti,Ts,driving;
		int n,stim_gate,i,j1,k,stim_site,clamp;
		double Fctrl(double T_time, int stim_gate, double Ts);		

		//Host and Device Variables Settings 	
		size_t ArraySize = NDIM*Blocknum*Length*sizeof(double);	
		double *h_state_var,*h_vnew;
		double *d_state_var,*d_vnew;
		
		h_state_var=(double *)malloc(ArraySize);
		h_vnew=(double *)malloc(Blocknum*Length*sizeof(double));  
		cudaMalloc( (void**)&d_state_var,ArraySize );
		cudaMalloc( (void**)&d_vnew,Blocknum*Length*sizeof(double) );
		
		//APD and EAD Variables
		size_t ArraySize_doub = Blocknum*Length*sizeof(double);
		size_t ArraySize_int = Blocknum*Length*sizeof(int); 
		double *EAD_amp_max,*v_takeoff_max;
		double *APD,*EAD_amp,*EAD_min,*EAD_max,*v_takeoff,*EAD_period;
		int *APD_gate,*EAD_gate,*EAD_times,*EAD_count;
		double *dev_APD,*dev_EAD_amp,*dev_EAD_min,*dev_EAD_max,*dev_v_takeoff,*dev_EAD_period;
		int *dev_APD_gate,*dev_EAD_gate,*dev_EAD_times,*dev_EAD_count;

		EAD_amp_max=(double *)malloc(ArraySize_doub);
		v_takeoff_max=(double *)malloc(ArraySize_doub); //MAX
		APD=(double *)malloc(ArraySize_doub);
		APD_gate=(int *)malloc(ArraySize_int);
		EAD_gate=(int *)malloc(ArraySize_int);
		EAD_times=(int *)malloc(ArraySize_int);
		EAD_count=(int *)malloc(ArraySize_int);	
		EAD_min=(double *)malloc(ArraySize_doub);
		EAD_max=(double *)malloc(ArraySize_doub);
		EAD_amp=(double *)malloc(ETM*ArraySize_doub);
		EAD_period=(double *)malloc(ETM*ArraySize_doub);
		v_takeoff=(double *)malloc(ETM*ArraySize_doub);				
		cudaMalloc((void**)&dev_APD,ArraySize_doub);
		cudaMalloc((void**)&dev_APD_gate,ArraySize_int);
		cudaMalloc((void**)&dev_EAD_gate,ArraySize_int);
		cudaMalloc((void**)&dev_EAD_times,ArraySize_int);
		cudaMalloc((void**)&dev_EAD_count,ArraySize_int);
		cudaMalloc((void**)&dev_EAD_max,ArraySize_doub);
		cudaMalloc((void**)&dev_EAD_min,ArraySize_doub);
		cudaMalloc((void**)&dev_EAD_amp,ETM*ArraySize_doub);
		cudaMalloc((void**)&dev_EAD_period,ETM*ArraySize_doub);
		cudaMalloc((void**)&dev_v_takeoff,ETM*ArraySize_doub);	
		for(i=0;i<Blocknum;i++)
		{
				for(k=0;k<Length;k++)
				{		
						EAD_amp_max[k+Length*i]=0.0;v_takeoff_max[k+Length*i]=-100.0;
						APD_gate[k+Length*i]=0;EAD_gate[k+Length*i]=0;
						EAD_times[k+Length*i]=0;EAD_count[k+Length*i]=0;APD[k+Length*i]=0.0;
						for(j1=0;j1<ETM;j1++)
						{
								EAD_amp[j1+ETM*(k+Length*i)]=-10.0;v_takeoff[j1+ETM*(k+Length*i)]=-100.0;
								EAD_period[j1+ETM*(k+Length*i)]=0.0;
						}
				}
		}
		cudaMemcpy( dev_APD,APD,ArraySize_doub,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_APD_gate,APD_gate,ArraySize_int,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_gate,EAD_gate,ArraySize_int,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_times,EAD_times,ArraySize_int,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_count,EAD_count,ArraySize_int,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_max,EAD_max,ArraySize_doub,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_min,EAD_min,ArraySize_doub,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_amp,EAD_amp,ETM*ArraySize_doub,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_EAD_period,EAD_period,ETM*ArraySize_doub,cudaMemcpyHostToDevice );
		cudaMemcpy( dev_v_takeoff,v_takeoff,ETM*ArraySize_doub,cudaMemcpyHostToDevice );
		//APDs and EADs
				
		int *EAD_times_pause,*dev_EAD_times_pause;
		EAD_times_pause=(int *)malloc(Blocknum*sizeof(int));
		cudaMalloc((void**)&dev_EAD_times_pause,Blocknum*sizeof(int));
		for(j1=0;j1<Blocknum;j1++)
		{ 
				EAD_times_pause[j1]=0;
		}
		cudaMemcpy( dev_EAD_times_pause,EAD_times_pause,Blocknum*sizeof(int),cudaMemcpyHostToDevice );
		
		
		
		int *APD_count,*dev_APD_count;
		double *APD_time,*dev_APD_time;
		APD_count=(int *)malloc(Blocknum*sizeof(int));
		cudaMalloc((void**)&dev_APD_count,Blocknum*sizeof(int));
		APD_time=(double *)malloc(Blocknum*sizeof(double));
		cudaMalloc((void**)&dev_APD_time,Blocknum*sizeof(double));
		for(j1=0;j1<Blocknum;j1++)
		{ 
				APD_count[j1]=0;APD_time[j1]=10000000.0;
		}
		cudaMemcpy( dev_APD_count,APD_count,Blocknum*sizeof(int),cudaMemcpyHostToDevice );
		cudaMemcpy( dev_APD_time,APD_time,Blocknum*sizeof(double),cudaMemcpyHostToDevice );
		
		
			
		//PARAs Settings 	
        srand((unsigned)time(0)+(int)(Para1*1000.0)); 
		size_t ArraySize_Para = PARA_NUM*Blocknum*sizeof(double);	
		double *h_Para_set,*d_Para_set;
		h_Para_set=(double *)malloc(ArraySize_Para);
		cudaMalloc( (void**)&d_Para_set,ArraySize_Para);
		for(j1=0;j1<Blocknum;j1++)  
		{ 
				h_Para_set[0*Blocknum+j1]= 12.50e0; 	 		//G_Na
				h_Para_set[1*Blocknum+j1]= 0.180e0; 			//G_si
			
				h_Para_set[2*Blocknum+j1]= 6.0e0;				//tau_m
				h_Para_set[3*Blocknum+j1]= 0.350e0;				//tau_h
				h_Para_set[4*Blocknum+j1]= 1.0e0;				//tau_j
				h_Para_set[5*Blocknum+j1]= 3.50e0;				//m_shift
				h_Para_set[6*Blocknum+j1]= 3.0e0;				//h_shift  j_shift
			
				h_Para_set[7*Blocknum+j1]= 0.150e0;				//tau_d
				h_Para_set[8*Blocknum+j1]= 0.50e0;				//tau_f
				h_Para_set[9*Blocknum+j1]= -10.0e0;				//d_shift  f_shift
			
		}
		cudaMemcpy(d_Para_set,h_Para_set,ArraySize_Para,cudaMemcpyHostToDevice);
		
		
		get_initial_state(h_state_var); 
		for(j1=0;j1<Blocknum;j1++)  
		{ 
				for(i=0;i<Length;i++) 
				{
						h_vnew[i+Length*j1]=h_state_var[pos(0,i,j1)]; 	
				}
		}
		cudaMemcpy(d_state_var,h_state_var,ArraySize,cudaMemcpyHostToDevice);
		cudaMemcpy(d_vnew,h_vnew,Blocknum*Length*sizeof(double),cudaMemcpyHostToDevice);
		
		stim_gate=2;Ts=t_STI;stim_site=1;clamp=0;
		for(n=0;n<=STEP;n++) 
		{
				T_time=n*dt;
				if(stim_gate==0&&T_time>1000.0) 
				{
						stim_gate=1;Ts=T_time;
				}  
                //Stimulation Signal
				Fsti=Fctrl(T_time,stim_gate,Ts);
				
				driving=0.0;
				update<<<Blocknum,Length>>>(d_state_var,d_vnew,Fsti,stim_site,clamp,T_time,
											dev_APD,dev_APD_gate,
											dev_EAD_gate,dev_EAD_times,dev_EAD_amp,dev_EAD_min,dev_EAD_max,
											dev_EAD_count,dev_v_takeoff,dev_EAD_period,dev_EAD_times_pause,
											driving,2,d_Para_set,Para1,dev_APD_count,dev_APD_time);
				
				if(n>=TEMPO&&fmod(n,100.0)<1e-6) 
				{
						cudaMemcpy(h_state_var,d_state_var,ArraySize,cudaMemcpyDeviceToHost);
						fprintf(fileopen1,"%20.12f",T_time);
						double c_1=0.0e0;
						for(int cell_j1=2;cell_j1<Length-1;cell_j1=cell_j1+Lfactor)
						{
								fprintf(fileopen1,"%20.12f",h_state_var[pos(0,cell_j1,0)]-Vshift*c_1);c_1=c_1+1.0e0;
						}
						fprintf(fileopen1,"\n");
						//FILE 1 of Time Series
				}
				
		}


		cudaMemcpy(EAD_times_pause,dev_EAD_times_pause,Blocknum*sizeof(int),cudaMemcpyDeviceToHost); 
		for(i=0;i<Blocknum;i++)
		{
				/*
				fprintf(fileopen2,"%20.12f",i*1.0);
				for(int Num_i=0;Num_i<PARA_NUM;Num_i++)
				{
						fprintf(fileopen2,"%20.12f",h_Para_set[i+Blocknum*Num_i]);
				}
				*/
				fprintf(fileopen2,"%20.12f%20.12f%20.12f\n",x_D,y_D,EAD_times_pause[i]*1.0);
				//---- PVC map --------------------------------------------------------------------------------------------------------------------------------------------------------
		}
		
		free(h_state_var);free(h_vnew);
		cudaFree(d_state_var);cudaFree(d_vnew);
						
		free(EAD_amp);free(EAD_min);free(EAD_max);free(v_takeoff);free(EAD_amp_max);
		free(EAD_period);free(v_takeoff_max);
		free(EAD_gate);free(EAD_times);free(EAD_count);
			
		cudaFree(dev_EAD_amp);cudaFree(dev_EAD_min);cudaFree(dev_EAD_max);
		cudaFree(dev_v_takeoff);cudaFree(dev_EAD_period);
		cudaFree(dev_EAD_gate);cudaFree(dev_EAD_times);cudaFree(dev_EAD_count);
		return(0);
}


double Fctrl(double T_time, int stim_gate, double Ts)
{
		double FF=0.0;
	
		if(stim_gate==1&&T_time>=Ts&&T_time-Ts<=STIM_OCT) //stim_gate==1&&(T_time-Ts)-floor((T_time-Ts)/BCL)*BCL<=STIM_OCT
				FF=M_STIM;
		else if(stim_gate==2&&fmod(T_time,Interval)<=Ts+STIM_OCT&&fmod(T_time,Interval)>=Ts&&T_time<Interval*(N_PREPACE-0.10)) //T_time>=Ts&&T_time-Ts<=STIM_OCT
				FF=M_STIM;
		else
				FF=0.0;
		return(FF);
}