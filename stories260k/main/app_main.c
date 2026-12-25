#include "stories.h"
#include <stdio.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
static stories_state *s;
static void generate(const char *prompt){
 int ids[STORIES_CTX];int n=stories_encode(prompt,ids,STORIES_CTX);if(n<0){puts("Prompt too long");return;}
 stories_reset(s);const float *l=NULL;for(int i=0;i<n;i++)l=stories_step(s,ids[i]);
 printf("%s",prompt);uint32_t seed=20261225;int prev=ids[n-1];
 for(int j=n;j<STORIES_CTX&&l;j++){int t=stories_sample(l,.8f,&seed);if(t==1||t==2)break;fputs(stories_piece(prev,t),stdout);fflush(stdout);prev=t;l=stories_step(s,t);if((j&3)==0)vTaskDelay(1);}
 puts("");
}
void app_main(void){
 s=stories_new();if(!s){puts("Insufficient RAM; rebuild with smaller STORIES_CTX");return;}
 printf("Stories260K int8: state %u bytes\n",(unsigned)stories_state_bytes());generate("Once upon a time, there was a little boy named Tim.");setvbuf(stdin,NULL,_IONBF,0);
 char buf[128];unsigned n=0;
 for(;;){int c=getchar();if(c<0){clearerr(stdin);vTaskDelay(pdMS_TO_TICKS(20));continue;}if(c=='\n'||c=='\r'){if(n){buf[n]=0;generate(buf);n=0;}}else if(n<sizeof buf-1)buf[n++]=(char)c;}
}
