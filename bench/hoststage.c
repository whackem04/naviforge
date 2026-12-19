
// hoststage.c: measure host-staged GPU0->GPU1->GPU0 copy round-trip latency (Vulkan, stdlib+libvulkan only)
// usage: ./hoststage [iters]
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "vk error %d at %s:%d\n", r_, __FILE__, __LINE__); exit(2);} } while (0)
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e6 + t.tv_nsec/1e3; }
typedef struct { VkPhysicalDevice pd; VkDevice dev; VkQueue q; uint32_t qf; VkCommandPool pool; VkPhysicalDeviceMemoryProperties mp; char name[256]; } Dev;
static uint32_t memtype(Dev *d, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid){
  for (uint32_t i=0;i<d->mp.memoryTypeCount;i++) if ((bits&(1u<<i)) && (d->mp.memoryTypes[i].propertyFlags&want)==want && !(d->mp.memoryTypes[i].propertyFlags&avoid)) return i;
  fprintf(stderr,"no memtype\n"); exit(2);
}
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; } Buf;
static Buf mkbuf(Dev *d, VkDeviceSize sz, int host){
  Buf b={0}; VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=sz,.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(d->dev,&bi,NULL,&b.buf)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d->dev,b.buf,&mr);
  uint32_t t = host ? memtype(d,mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0)
                    : memtype(d,mr.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (host) { // prefer cached host memory for CPU memcpy out
    for (uint32_t i=0;i<d->mp.memoryTypeCount;i++) if ((mr.memoryTypeBits&(1u<<i))) { VkMemoryPropertyFlags f=d->mp.memoryTypes[i].propertyFlags;
      if ((f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && !(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { t=i; break; } } }
  VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size,.memoryTypeIndex=t};
  CK(vkAllocateMemory(d->dev,&ai,NULL,&b.mem)); CK(vkBindBufferMemory(d->dev,b.buf,b.mem,0));
  if (host) CK(vkMapMemory(d->dev,b.mem,0,sz,0,&b.map));
  return b;
}
static VkCommandBuffer mkcb(Dev *d){ VkCommandBuffer cb; VkCommandBufferAllocateInfo a={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=d->pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1}; CK(vkAllocateCommandBuffers(d->dev,&a,&cb)); return cb; }
static void record(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, VkDeviceSize sz){
  VkCommandBufferBeginInfo b={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb,&b));
  VkBufferCopy c={0,0,sz}; vkCmdCopyBuffer(cb,src,dst,1,&c);
  VkMemoryBarrier mb={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};
  vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,NULL,0,NULL);
  CK(vkEndCommandBuffer(cb));
}
static void submit_wait(Dev *d, VkCommandBuffer cb, VkFence f){ VkSubmitInfo s={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb}; CK(vkQueueSubmit(d->q,1,&s,f)); CK(vkWaitForFences(d->dev,1,&f,VK_TRUE,UINT64_MAX)); CK(vkResetFences(d->dev,1,&f)); }
static int cmpd(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
int main(int argc,char**argv){
  int iters = argc>1?atoi(argv[1]):2000;
  VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_1};
  VkInstanceCreateInfo ici={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app}; VkInstance inst; CK(vkCreateInstance(&ici,NULL,&inst));
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,NULL); VkPhysicalDevice pds[16]; if(n>16)n=16; vkEnumeratePhysicalDevices(inst,&n,pds);
  Dev devs[2]; int nd=0;
  for(uint32_t i=0;i<n && nd<2;i++){ VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i],&p); if(!strstr(p.deviceName,"7900 XT")) continue;
    Dev *d=&devs[nd]; d->pd=pds[i]; snprintf(d->name,sizeof d->name,"%s",p.deviceName); vkGetPhysicalDeviceMemoryProperties(d->pd,&d->mp);
    uint32_t qn=0; vkGetPhysicalDeviceQueueFamilyProperties(d->pd,&qn,NULL); VkQueueFamilyProperties qp[16]; if(qn>16)qn=16; vkGetPhysicalDeviceQueueFamilyProperties(d->pd,&qn,qp);
    d->qf=0; for(uint32_t k=0;k<qn;k++) if(qp[k].queueFlags&VK_QUEUE_TRANSFER_BIT){ d->qf=k; break; }
    float pr=1; VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=d->qf,.queueCount=1,.pQueuePriorities=&pr};
    VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi}; CK(vkCreateDevice(d->pd,&di,NULL,&d->dev));
    vkGetDeviceQueue(d->dev,d->qf,0,&d->q); VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=d->qf}; CK(vkCreateCommandPool(d->dev,&pi,NULL,&d->pool));
    VkPhysicalDeviceIDProperties idp={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES}; VkPhysicalDeviceProperties2 p2={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&idp}; vkGetPhysicalDeviceProperties2(d->pd,&p2);
    printf("dev%d: %s pci %02x:%02x.%x\n", nd, d->name, idp.deviceLUIDValid?0:p2.properties.limits.maxBoundDescriptorSets*0 + idp.deviceUUID[0]*0, 0, 0);
    nd++; }
  if (nd<2){ fprintf(stderr,"need 2 XT devices, found %d\n",nd); return 2; }
  VkDeviceSize sizes[]={32*1024, 256*1024, 1024*1024, 16*1024*1024};
  VkFence f0,f1; VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; CK(vkCreateFence(devs[0].dev,&fi,NULL,&f0)); CK(vkCreateFence(devs[1].dev,&fi,NULL,&f1));
  // empty submit+wait overhead on dev0
  { VkCommandBuffer cb=mkcb(&devs[0]); VkCommandBufferBeginInfo b={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb,&b)); CK(vkEndCommandBuffer(cb));
    for(int i=0;i<50;i++) submit_wait(&devs[0],cb,f0); double t=now_us(); for(int i=0;i<iters;i++) submit_wait(&devs[0],cb,f0); printf("empty submit+fence wait dev0: %.1f us\n",(now_us()-t)/iters); }
  printf("size_kib,oneway_gpu_us_median,oneway_cpu_copy_us_median,roundtrip_hoststaged_us_median,roundtrip_p90,roundtrip_min,rt_with_cpu_memcpy_us_median\n");
  for (size_t si=0; si<sizeof sizes/sizeof sizes[0]; si++){
    VkDeviceSize sz=sizes[si];
    Buf a_loc=mkbuf(&devs[0],sz,0), a_host=mkbuf(&devs[0],sz,1), b_loc=mkbuf(&devs[1],sz,0), b_host=mkbuf(&devs[1],sz,1);
    VkCommandBuffer a_dl=mkcb(&devs[0]), a_ul=mkcb(&devs[0]), b_dl=mkcb(&devs[1]), b_ul=mkcb(&devs[1]);
    record(a_dl,a_loc.buf,a_host.buf,sz); record(b_ul,b_host.buf,b_loc.buf,sz); record(b_dl,b_loc.buf,b_host.buf,sz); record(a_ul,a_host.buf,a_loc.buf,sz);
    // fill source
    memset(a_host.map, 0x5a, sz); submit_wait(&devs[0],a_ul,f0);
    double *rt=malloc(sizeof(double)*iters), *ow=malloc(sizeof(double)*iters), *cp=malloc(sizeof(double)*iters), *rtm=malloc(sizeof(double)*iters);
    int bad=0;
    for(int mode=0; mode<2; mode++){
      for(int it=-100; it<iters; it++){
        double t0=now_us();
        submit_wait(&devs[0],a_dl,f0);            // GPU0 local -> GPU0 host-visible
        double t1=now_us();
        if (mode==1) memcpy(b_host.map, a_host.map, sz); else memcpy(b_host.map, a_host.map, sz);
        double t2=now_us();
        submit_wait(&devs[1],b_ul,f1);            // GPU1 host-visible -> GPU1 local
        double t3=now_us();
        submit_wait(&devs[1],b_dl,f1);            // back: GPU1 local -> GPU1 host-visible
        memcpy(a_host.map, b_host.map, sz);
        submit_wait(&devs[0],a_ul,f0);            // GPU0 host-visible -> GPU0 local
        double t4=now_us();
        if (it>=0){ if(mode==0){ rt[it]=t4-t0; ow[it]=t3-t2 + (t1-t0); cp[it]=t2-t1; } else rtm[it]=t4-t0; }
      }
    }
    // verify content round-tripped
    submit_wait(&devs[0],a_dl,f0); unsigned char *p=a_host.map; for(VkDeviceSize k=0;k<sz;k+=4096) if(p[k]!=0x5a) bad++;
    qsort(rt,iters,sizeof(double),cmpd); qsort(ow,iters,sizeof(double),cmpd); qsort(cp,iters,sizeof(double),cmpd); qsort(rtm,iters,sizeof(double),cmpd);
    printf("%llu,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f%s\n",(unsigned long long)sz/1024, ow[iters/2], cp[iters/2], rt[iters/2], rt[iters*9/10], rt[0], rtm[iters/2], bad?" VERIFY_FAIL":"");
    free(rt);free(ow);free(cp);free(rtm);
  }
  return 0;
}
