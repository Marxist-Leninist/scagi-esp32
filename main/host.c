#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
int main(int argc,char **argv){if(argc<2)return 2;const char *p=argv[1];scagi_model m;int32_t l[SCAGI_VOCAB];scagi_reset(&m);if(!*p)p=" ";for(;*p;p++)scagi_step(&m,*p,l);
 if(argc>2&&!strcmp(argv[2],"--dump")){for(int i=0;i<SCAGI_STATE;i++)printf("%d ",m.h[i]);puts("");for(int i=0;i<SCAGI_VOCAB;i++)printf("%d ",l[i]);puts("");return 0;}
 printf("%s",argv[1]);for(int i=0;i<80;i++){char c=scagi_pick(l);putchar(c);scagi_step(&m,c,l);}puts("");return 0;}
