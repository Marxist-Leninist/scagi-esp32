#include "stories.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv){
 if(argc<2)return 2;
 stories_state *s=stories_new();if(!s)return 3;
 int ids[STORIES_CTX];int n=stories_encode(argv[1],ids,STORIES_CTX);if(n<0){stories_free(s);return 4;}
 if(argc>2&&!strcmp(argv[2],"--tokens")){for(int i=0;i<n;i++)printf("%d ",ids[i]);puts("");stories_free(s);return 0;}
 const float *l=NULL;for(int i=0;i<n;i++){l=stories_step(s,ids[i]);if(!l)return 5;if(argc>2&&!strcmp(argv[2],"--dump")){for(int j=0;j<512;j++)printf("%.9g ",l[j]);puts("");}}
 if(argc>2&&!strcmp(argv[2],"--dump")){stories_free(s);return 0;}
 printf("%s",argv[1]);uint32_t seed=20261225;int prev=ids[n-1];
 for(int j=n;j<STORIES_CTX;j++){int token=stories_sample(l,.8f,&seed);if(token==1||token==2)break;fputs(stories_piece(prev,token),stdout);prev=token;l=stories_step(s,token);}
 puts("");fprintf(stderr,"state bytes: %zu\n",stories_state_bytes());stories_free(s);return 0;
}
