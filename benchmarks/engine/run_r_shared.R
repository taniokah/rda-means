
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 9)
xfile <- args[1]; n <- as.integer(args[2]); d <- as.integer(args[3]); k <- as.integer(args[4])
cfile <- args[5]; max_iter <- as.integer(args[6]); cent_out <- args[7]; lab_out <- args[8]
meta_out <- args[9]
X <- matrix(readBin(xfile, what="double", n=n*d, size=8, endian="little"),
            nrow=n, ncol=d, byrow=TRUE)
C0 <- matrix(readBin(cfile, what="double", n=k*d, size=8, endian="little"),
             nrow=k, ncol=d, byrow=TRUE)
stopifnot(nrow(X)==n, ncol(X)==d, nrow(C0)==k, ncol(C0)==d)
start <- proc.time()[["elapsed"]]
fit <- stats::kmeans(X, centers=C0, nstart=1, iter.max=max_iter,
                     algorithm="Hartigan-Wong")
elapsed <- proc.time()[["elapsed"]] - start
writeBin(as.double(t(fit$centers)), cent_out, size=8, endian="little")
writeBin(as.integer(fit$cluster - 1L), lab_out, size=4, endian="little")
writeLines(c(paste("fit_seconds", format(elapsed,digits=17),sep="\t"),
             paste("ifault", fit$ifault,sep="\t"),
             paste("iterations",fit$iter,sep="\t"),
             paste("train_sse_package",format(fit$tot.withinss,digits=17),sep="\t"),
             "init_mode\texternal_exact_c0"), meta_out)
