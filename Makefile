OBJECTS 	= main.cu
EXECUTABLE 	= 0.out
CC 			= nvcc
FLAGS = -std=c++11

Device_NUM	= 0
PARAM		= tau_m_f
#G_Na, G_si, G_to, G_K1, G_K
# m_shift, h_shift, tau_m_f, tau_h_f
PARAM1		= 1.0
PARAM2		= 0.0

# Paras Set
G_K_opt     = 0.2820
G_to_opt	= 0.0
G_K1_opt	= 0.6047
G_Na_opt	= 23.0
G_si_opt	= 0.09

DIFF		= 0.0010

default: all

all: LR1 

LR1:
	$(CC) $(FLAGS) $(OBJECTS) -o $(EXECUTABLE) -D LR1 -D Device_NUM=${Device_NUM} -D PARAM=${PARAM} -D PARAM1=${PARAM1} -D PARAM2=${PARAM2} -D G_Na_opt=${G_Na_opt} -D G_si_opt=${G_si_opt} -D G_to_opt=${G_to_opt} -D G_K1_opt=${G_K1_opt} -D G_K_opt=${G_K_opt} -D DIFF=${DIFF} 

clean:
	-rm -f *$(EXECUTABLE)

