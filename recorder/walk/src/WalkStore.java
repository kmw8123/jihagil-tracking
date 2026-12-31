package kr.jihagil.recorder;

import android.content.*;
import android.net.Uri;
import android.os.*;
import android.provider.MediaStore;
import java.io.*;
import java.util.*;

/** Atomic, local export. An interrupted archive is retried the next time the app opens. */
final class WalkStore {
    static File root(Context context){return new File(context.getNoBackupFilesDir(),"pending");}
    static final Set<String> active=Collections.synchronizedSet(new HashSet<String>());
    static synchronized String publish(Context context,File dir)throws IOException {
        String name="Jihagil-"+dir.getName().substring(0,12)+".zip";
        if(Build.VERSION.SDK_INT>=29){
            ContentValues info=new ContentValues();
            info.put(MediaStore.MediaColumns.DISPLAY_NAME,name);
            info.put(MediaStore.MediaColumns.MIME_TYPE,"application/zip");
            info.put(MediaStore.MediaColumns.RELATIVE_PATH,Environment.DIRECTORY_DOWNLOADS+"/Jihagil");
            info.put(MediaStore.MediaColumns.IS_PENDING,1);
            ContentResolver cr=context.getContentResolver();
            Uri uri=cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI,info);
            if(uri==null)throw new IOException("Downloads unavailable");
            boolean success=false;
            try{
                OutputStream stream=cr.openOutputStream(uri,"w");
                if(stream==null)throw new IOException("Downloads unavailable");
                WalkLog.archive(dir,stream);
                info.clear();info.put(MediaStore.MediaColumns.IS_PENDING,0);
                if(cr.update(uri,info,null,null)!=1)throw new IOException("Downloads pending");
                success=true;
            }finally{if(!success)cr.delete(uri,null,null);}
        }else{
            File base=new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),"Jihagil");
            if(!base.isDirectory()&&!base.mkdirs())throw new IOException("Downloads unavailable");
            File tmp=File.createTempFile(".partial-",".tmp",base);
            try{
                WalkLog.archive(dir,new FileOutputStream(tmp));
                java.nio.file.Files.move(tmp.toPath(),new File(base,name).toPath());
            }finally{tmp.delete();}
        }
        WalkLog.clearPublished(dir);
        return name;
    }
    static synchronized int recover(Context ctx){
        File[] entries=root(ctx).listFiles();
        int count=0;
        if(entries!=null)for(File f:entries){
            if(active.contains(f.getName())||!f.getName().matches("[0-9a-f]{32}")||!new File(f,"session.json").isFile()) continue;
            try{publish(ctx,f);count++;}
            catch(IOException|RuntimeException e){return -1;}
        }
        return count;
    }
}
