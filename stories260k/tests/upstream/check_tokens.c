#define main upstream_main
#include "run.c"
#undef main
int main(int argc,char **argv){if(argc!=3)return 2;Tokenizer t;build_tokenizer(&t,argv[1],512);int *ids=malloc((strlen(argv[2])+3)*sizeof *ids);int n;encode(&t,argv[2],1,0,ids,&n);for(int i=0;i<n;i++)printf("%d ",ids[i]);puts("");free(ids);free_tokenizer(&t);return 0;}
