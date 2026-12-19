#include <math.h>
#include <float.h>
#define N 51
static void dfs_e(int u,int par,const unsigned char adj[N][N],const unsigned char risk[N][N],int *disc,int *low,int *timer,int *edge){disc[u]=low[u]=++*timer;for(int v=0;v<N;v++)if(adj[u][v]){if(!disc[v]){dfs_e(v,u,adj,risk,disc,low,timer,edge);if(low[v]<low[u])low[u]=low[v];if(low[v]>disc[u]&&risk[u][v])*edge=1;}else if(v!=par&&disc[v]<low[u])low[u]=disc[v];}}
void graph51(const double*,const double*,const double*,int*);
void compare(const double *pos,const double *cur,const double *outer,const double *inner,double *ans){
 double w[N][N],best[N],margin=0; unsigned char adj[N][N]={{0}},risk[N][N]={{0}},used[N]={0};int old[3],now[3];graph51(pos,outer,inner,old);graph51(cur,outer,inner,now);
 for(int i=0;i<N;i++){best[i]=DBL_MAX;w[i][i]=0;for(int j=0;j<i;j++){double ds=0;for(int k=0;k<3;k++){double d=pos[3*i+k]-pos[3*j+k];ds+=d*d;}w[i][j]=w[j][i]=outer[N*i+j]>0?sqrt(ds/outer[N*i+j]):DBL_MAX;if(ds<=outer[N*i+j]){adj[i][j]=adj[j][i]=1;if(ds>inner[N*i+j])risk[i][j]=risk[j][i]=1;}}}
 best[0]=0;for(int i=0;i<N;i++){int u=-1;for(int j=0;j<N;j++)if(!used[j]&&(u<0||best[j]<best[u]))u=j;used[u]=1;if(best[u]>margin)margin=best[u];for(int j=0;j<N;j++)if(!used[j]&&w[u][j]<best[j])best[j]=w[u][j];}
 int disc[N]={0},low[N]={0},timer=0,edge=0;dfs_e(0,-1,adj,risk,disc,low,&timer,&edge);ans[0]=old[0];ans[1]=old[1];ans[2]=old[2];ans[3]=old[0]||edge;ans[4]=margin;ans[5]=now[0];}
void compare_batch(const double *pos,const double *cur,const double *outer,const double *inner,double *ans,int t){for(int i=0;i<t;i++)compare(pos+i*N*3,cur+i*N*3,outer+i*N*N,inner+i*N*N,ans+i*6);}
