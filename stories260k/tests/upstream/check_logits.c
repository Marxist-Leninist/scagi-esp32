#define main upstream_main
#include "run.c"
#undef main
int main(int argc,char **argv){
 if(argc<3)return 2;
 Transformer tr;build_transformer(&tr,argv[1]);
 for(int i=2;i<argc;i++){
  float* z=forward(&tr,atoi(argv[i]),i-2);
  for(int j=0;j<tr.config.vocab_size;j++)printf("%.9g ",z[j]);
  puts("");
 }
 free_transformer(&tr);return 0;
}
