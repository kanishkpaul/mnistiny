/* one_image EXE IMAGES PROGRAM FROM TO: runs EXE once per 784-byte image. The image file is on stdin, moved to the right place,
   the program file is on file handle 3, the environment is empty. Prints one character per image, x if there is no single digit. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
int main(int c,char**v){
  if(c<6)return 2;
  char*env[]={0},*arg[]={v[1],0};
  for(int i=atoi(v[4]);i<atoi(v[5]);i++){
    int p[2];if(pipe(p))return 3;
    pid_t q=fork();
    if(!q){
      int f=open(v[2],O_RDONLY),g=open(v[3],O_RDONLY),o;lseek(f,784L*i,SEEK_SET);
      f=fcntl(f,F_DUPFD,20);g=fcntl(g,F_DUPFD,20);o=fcntl(p[1],F_DUPFD,20);
      dup2(f,0);dup2(g,3);dup2(o,1);for(int k=4;k<64;k++)close(k);
      execve(v[1],arg,env);_exit(9);
    }
    close(p[1]);char r[8];int n=read(p[0],r,8);close(p[0]);waitpid(q,0,0);
    putchar(n==1&&r[0]>='0'&&r[0]<='9'?r[0]:'x');
  }
  return 0;
}
