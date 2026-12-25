#include <stdio.h>
#include "model.h"
#include "weights.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
static void generate(const char *prompt){
 scagi_model m;scagi_reset(&m);int32_t logits[SCAGI_V];
 if(!*prompt) prompt="the ";
 for(const char *s=prompt;*s;s++)scagi_step(&m,*s,logits);
 printf("%s",prompt);
 for(int i=0;i<80;i++){char c=scagi_pick(logits);putchar(c);scagi_step(&m,c,logits);}
 printf("\n");
}
void app_main(void){
 printf("\nScAGI ESP32 offline neural character model\n");generate("the oak");
 char line[128];size_t n=0;printf("Type a prompt and press Enter:\n");fflush(stdout);
 for(;;){int c=getchar();if(c<0){vTaskDelay(pdMS_TO_TICKS(20));continue;}if(c=='\n'||c=='\r'){if(n){line[n]=0;generate(line);n=0;printf("> ");fflush(stdout);}}else if(n<sizeof(line)-1){line[n++]=(char)c;}}
}
