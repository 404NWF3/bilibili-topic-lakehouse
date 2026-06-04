FROM apache/hive:4.0.0

# apache/hive:4.0.0 is built with Hadoop 3.3.6. Hive Metastore needs the
# matching S3A connector and AWS SDK on its own classpath to create namespaces
# whose warehouse location uses s3a://.
ADD --chmod=0644 https://repo.maven.apache.org/maven2/org/apache/hadoop/hadoop-aws/3.3.6/hadoop-aws-3.3.6.jar /opt/hive/lib/hadoop-aws-3.3.6.jar
ADD --chmod=0644 https://repo.maven.apache.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.367/aws-java-sdk-bundle-1.12.367.jar /opt/hive/lib/aws-java-sdk-bundle-1.12.367.jar

COPY core-site.xml /opt/hadoop/etc/hadoop/core-site.xml
