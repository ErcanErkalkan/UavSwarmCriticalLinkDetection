#include <stdint.h>
#include <math.h>
#define N 51
static int root(int *p,int i){while(p[i]!=i){p[i]=p[p[i]];i=p[i];}return i;}
static void dfs(int u,int par,const unsigned char adj[N][N],int *disc,int *low,int *timer,int *bridge){disc[u]=low[u]=++*timer;for(int v=0;v<N;v++)if(adj[u][v]){if(!disc[v]){dfs(v,u,adj,disc,low,timer,bridge);if(low[v]<low[u])low[u]=low[v];if(low[v]>disc[u])*bridge=1;}else if(v!=par&&disc[v]<low[u])low[u]=disc[v];}}
void graph51(const double *pos,const double *outer,const double *inner,int *ans){int p[N],q[N],nc=N,ni=N;unsigned char adj[N][N]={{0}};for(int i=0;i<N;i++)p[i]=q[i]=i;for(int i=0;i<N;i++)for(int j=0;j<i;j++){double ds=0;for(int k=0;k<3;k++){double d=pos[3*i+k]-pos[3*j+k];ds+=d*d;}if(ds<=outer[N*i+j]){adj[i][j]=adj[j][i]=1;int a=root(p,i),b=root(p,j);if(a!=b){p[a]=b;nc--;}if(ds<=inner[N*i+j]){a=root(q,i);b=root(q,j);if(a!=b){q[a]=b;ni--;}}}}if(nc>1){ans[0]=ans[1]=ans[2]=1;return;}int disc[N]={0},low[N]={0},timer=0,bridge=0;dfs(0,-1,adj,disc,low,&timer,&bridge);ans[0]=0;ans[1]=bridge&&(ni>1);ans[2]=bridge;}
void replay_batch(const double *pos,const double *outer,const double *inner,int *ans,int r,int t){for(int j=0;j<r;j++)for(int i=0;i<t;i++)graph51(pos+(j*t+i)*N*3,outer+i*N*N,inner+i*N*N,ans+(j*t+i)*3);}
